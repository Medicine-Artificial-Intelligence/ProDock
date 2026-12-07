"""Isolated, explicit interfaces for experimental pose-prediction engines.

These are deliberately separate from the interchangeable PDBQT backend registry:
their prepared input and model contracts differ. No engine or model is installed
or downloaded by these interfaces, and no scientific qualification is implied.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

from .gpu_common import gpu_memory_budget, run_captured
from .runtime import atomic_json, cpu_allocation, file_digest, gpu_device, gpu_owner

ENGINES = {"unidock2-free", "unidock2-constrained", "diffdock-l", "surfdock"}
SURFDOCK_TABLES = frozenset({
    ".so3_omegas_array2.npy",
    ".so3_cdf_vals2.npy",
    ".so3_score_norms2.npy",
    ".so3_exp_score_norms2.npy",
    ".p.npy",
    ".score.npy",
})


@dataclass
class ExperimentalRequest:
    engine: str
    job_id: str
    receptor: str
    ligand: str
    output_dir: str
    asset_manifest: str
    seed: int
    experimental: bool = False
    cpu: int = 1
    device: int = 0
    timeout: float | None = None
    center: tuple[float, float, float] | None = None
    size: tuple[float, float, float] | None = None
    ligand_reference: str | None = None
    reference_sdf: str | None = None
    atom_mapping: dict[str, int] | None = None
    pocket: str | None = None
    surface: str | None = None
    esm_embeddings: str | None = None
    pocket_definition: str | None = None
    allow_engine_preparation: bool = False
    options: dict[str, Any] = field(default_factory=dict)


def _asset(path, expected):
    path = Path(path).resolve()
    if not path.is_file() or file_digest(path) != expected:
        raise ValueError(f"Experimental asset is missing or does not match its SHA-256: {path}")
    return str(path)


def _surfdock_runtime(value):
    """Resolve a staged entrypoint and a complete, isolated lookup-table set."""
    if (
        not isinstance(value, dict)
        or not {"entrypoint", "lookup_tables"} <= set(value)
        or set(value) - {"entrypoint", "lookup_tables", "python_support"}
    ):
        raise ValueError("SurfDock runtime must bind its entrypoint and lookup tables")
    tables = value["lookup_tables"]
    if not isinstance(tables, dict) or set(tables) != SURFDOCK_TABLES:
        raise ValueError("SurfDock runtime requires all six exact native lookup tables")
    records = [value["entrypoint"], *tables.values()]
    if any(not isinstance(record, dict) or set(record) != {"path", "sha256"} for record in records):
        raise ValueError("SurfDock runtime files require exact path and SHA-256 descriptors")
    for record in records:
        record["path"] = _asset(record["path"], record["sha256"])
    if Path(value["entrypoint"]["path"]).suffix != ".py":
        raise ValueError("SurfDock runtime entrypoint must be a Python file")
    paths = {name: Path(row["path"]) for name, row in tables.items()}
    if (
        any(path.name != name for name, path in paths.items())
        or len({path.parent for path in paths.values()}) != 1
    ):
        raise ValueError(
            "SurfDock lookup tables must share one isolated directory and preserve their exact filenames"
        )
    if "python_support" in value:
        from .experimental_runner import verify_python_support

        verify_python_support(value["python_support"])
    return value


def verify_assets(path: str, engine: str) -> dict:
    assets = json.loads(Path(path).read_text())
    family = "unidock2" if engine.startswith("unidock2") else engine
    if assets.get("engine") != family or not assets.get("source_commit"):
        raise ValueError("Asset manifest must name the engine and pinned source commit")
    # venv/bin/python commonly links to the base interpreter. The invocation
    # path, not the dereferenced bytes, selects pyvenv.cfg and dependencies.
    python = Path(assets.get("python", "")).expanduser().absolute()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError("An existing isolated Python interpreter is required")
    assets["python"] = str(python)
    code = Path(assets.get("source_directory", "")).resolve()
    sources = assets.get("source_files", {})
    entrypoint = {"diffdock-l": "inference.py", "surfdock": "inference_accelerate.py"}.get(family)
    if not sources or (entrypoint and entrypoint not in sources):
        raise ValueError("Asset manifest must hash the engine source files and entry point")
    python_sources = {
        str(p.relative_to(code)) for p in code.rglob("*.py") if ".git" not in p.relative_to(code).parts
    }
    if not python_sources or python_sources - set(sources):
        raise ValueError("Source manifest must cover all Python source files")
    for name, digest in sources.items():
        source = (code / name).resolve()
        if not source.is_relative_to(code):
            raise ValueError("Source manifest path escapes the source directory")
        _asset(source, digest)
    assets["source_directory"] = str(code)
    if family == "unidock2":
        assets["executable"] = _asset(assets["executable"], assets["binary_sha256"])
    if "surfdock_runtime" in assets:
        if family != "surfdock":
            raise ValueError("Only SurfDock can bind a SurfDock runtime")
        assets["surfdock_runtime"] = _surfdock_runtime(assets["surfdock_runtime"])
    models = assets.get("models", {})
    required = (
        set()
        if family == "unidock2"
        else {"score_checkpoint", "score_config", "confidence_checkpoint", "confidence_config"}
    )
    if family == "diffdock-l":
        required |= {"inference_config", "esm_checkpoint", "esm_regression"}
        if not assets.get("torch_home"):
            raise ValueError("DiffDock-L requires a prepared local TORCH_HOME containing ESM assets")
    if required - set(models):
        raise ValueError(f"Missing required model assets: {sorted(required - set(models))}")
    for name, record in models.items():
        record["path"] = _asset(record["path"], record["sha256"])
    for role in ("score", "confidence") if family != "unidock2" else ():
        if (
            Path(models[f"{role}_config"]["path"])
            != Path(models[f"{role}_checkpoint"]["path"]).parent / "model_parameters.yml"
        ):
            raise ValueError("Model configuration must be model_parameters.yml next to its checkpoint")
    if family == "diffdock-l":
        hub = Path(assets["torch_home"]).resolve() / "hub" / "checkpoints"
        for role, name in (
            ("esm_checkpoint", "esm2_t33_650M_UR50D.pt"),
            ("esm_regression", "esm2_t33_650M_UR50D-contact-regression.pt"),
        ):
            if Path(models[role]["path"]) != hub / name:
                raise ValueError("ESM checkpoints must already occupy their exact TORCH_HOME cache paths")
    return assets


def plan_experimental(request: ExperimentalRequest) -> dict:
    """Validate files/contracts and produce a concrete isolated-run payload."""
    if not request.experimental:
        raise ValueError("Set experimental=True to opt into an unqualified external pose engine")
    if request.engine not in ENGINES:
        raise ValueError(f"Unsupported experimental engine: {request.engine}")
    if (
        not request.job_id
        or not isinstance(request.seed, int)
        or isinstance(request.seed, bool)
        or not 0 <= request.seed < 2**31
    ):
        raise ValueError("An explicit job ID and integer seed in [0, 2**31) are required")
    if not isinstance(request.device, int) or isinstance(request.device, bool) or request.device < 0:
        raise ValueError("device must be a nonnegative CUDA-visible index")
    if (
        not isinstance(request.cpu, int)
        or isinstance(request.cpu, bool)
        or request.cpu < 1
        or request.cpu > cpu_allocation()
    ):
        raise ValueError("Experimental CPU count exceeds the allocated CPU budget")
    if request.timeout is not None and (not math.isfinite(request.timeout) or request.timeout <= 0):
        raise ValueError("timeout must be positive")
    assets = verify_assets(request.asset_manifest, request.engine)
    record = asdict(request)
    files = {}
    for name in ("receptor", "ligand", "ligand_reference", "reference_sdf", "pocket", "surface", "esm_embeddings"):
        value = record.get(name)
        if value is not None:
            path = Path(value).resolve()
            record[name] = str(path)
            if name == "ligand" and request.engine == "unidock2-free":
                manifest = path / "manifest.json"
                if (
                    not path.is_dir()
                    or not manifest.is_file()
                    or json.loads(manifest.read_text()).get("magic") != "ud2lig"
                ):
                    raise ValueError(
                        "UniDock2 requires a precomputed UD2LIG library, not implicit ligand preparation"
                    )
                library = json.loads(manifest.read_text())
                if (
                    library.get("spec_version") != 1
                    or library.get("n_ligands") != 1
                    or any(library.get("prep", {}).get(key) for key in ("template_docking", "covalent_ligand"))
                ):
                    raise ValueError(
                        "Free UniDock2 requires one-parent generic UD2LIG v1 without template/covalent preparation"
                    )
                files[name] = {
                    str(p.relative_to(path)): file_digest(p) for p in sorted(path.rglob("*")) if p.is_file()
                }
            else:
                if not path.is_file():
                    raise FileNotFoundError(path)
                files[name] = file_digest(path)
    if request.engine.startswith("unidock2"):
        if Path(request.receptor).suffix.lower() != ".dms" or not request.ligand_reference:
            raise ValueError("UniDock2 requires a prepared DMS receptor and one-parent SDF graph reference")
        if request.center is None or request.size is None:
            raise ValueError("UniDock2 requires an explicit search box")
        if request.engine.endswith("constrained"):
            if (
                not request.reference_sdf
                or not request.atom_mapping
                or Path(request.ligand).suffix.lower() != ".sdf"
                or not request.allow_engine_preparation
            ):
                raise ValueError(
                    "Constrained UniDock2 requires one-parent SDF, reference SDF, core atom mapping and"
                    " allow_engine_preparation=True; UD2LIG v1 does not support templates"
                )
            try:
                keys = [int(k) for k in request.atom_mapping]
                values = list(request.atom_mapping.values())
                valid = (
                    all(str(k) == str(original) and k >= 0 for k, original in zip(keys, request.atom_mapping))
                    and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in values)
                    and len(set(values)) == len(values)
                )
            except (TypeError, ValueError):
                valid = False
            if not valid:
                raise ValueError(
                    "Core atom mapping must contain nonnegative integer indices with unique target indices"
                )
        if request.engine.endswith("free") and (
            request.reference_sdf or request.atom_mapping or request.allow_engine_preparation
        ):
            raise ValueError("Free UniDock2 cannot silently consume constraint inputs")
        allowed = {"exhaustiveness"}
    else:
        if Path(request.receptor).suffix.lower() != ".pdb" or Path(request.ligand).suffix.lower() != ".sdf":
            raise ValueError("Diffusion adapters require prepared receptor PDB and single-parent ligand SDF")
        if (
            request.allow_engine_preparation
            or request.reference_sdf
            or request.atom_mapping
            or request.ligand_reference
        ):
            raise ValueError("Diffusion adapters cannot consume UniDock2 preparation/reference/constraint fields")
        allowed = {"samples_per_complex", "inference_steps", "actual_steps", "batch_size"}
        if request.engine == "diffdock-l" and (request.center is not None or request.size is not None):
            raise ValueError("DiffDock-L is a blind-docking interface; it cannot honor a Vina search box")
        if request.engine == "surfdock":
            if request.size is not None:
                raise ValueError("SurfDock consumes its prepared pocket, not a rectangular search box")
            if not all((
                request.pocket,
                request.surface,
                request.esm_embeddings,
                request.pocket_definition,
                request.center,
            )):
                raise ValueError(
                    "SurfDock requires prepared pocket, surface, ESM embeddings, center and pocket-definition"
                    " provenance"
                )
            if request.pocket_definition not in {"user", "predicted", "native_ligand"}:
                raise ValueError("Unknown SurfDock pocket-definition provenance")
            if Path(request.pocket).suffix.lower() != ".pdb" or Path(request.surface).suffix.lower() != ".ply":
                raise ValueError("SurfDock expects a PDB pocket and PLY surface")
            allowed |= {"save_docking_result_number"}
    if set(request.options) - allowed:
        raise ValueError(
            "Unsupported experimental options (covalent/Hermite modes are excluded):"
            f" {sorted(set(request.options) - allowed)}"
        )
    for key, value in request.options.items():
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    for name in ("center", "size"):
        value = getattr(request, name)
        if value is not None:
            if len(value) != 3 or not all(
                math.isfinite(float(v)) and (name != "size" or float(v) > 0) for v in value
            ):
                raise ValueError(f"Invalid {name}")
    record["output_dir"] = str(Path(request.output_dir).resolve())
    identity = {"request": record, "files": files, "assets": assets}
    footprint_request = {
        k: v
        for k, v in record.items()
        if k not in {"job_id", "output_dir", "asset_manifest", "timeout", "experimental"}
    }
    footprint_assets = {k: v for k, v in assets.items() if k != "memory_qualification"}
    identity["memory_signature"] = hashlib.sha256(
        json.dumps(
            {"request": footprint_request, "files": files, "assets": footprint_assets}, sort_keys=True
        ).encode()
    ).hexdigest()
    identity["request_sha256"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return identity


def check_memory_envelope(plan, memory):
    """Require separately measured evidence; PyTorch's allocator is not a GPU cap."""
    receipt = plan["assets"].get("memory_qualification", {})
    if receipt.get("signature") != plan["memory_signature"] or receipt.get("device_uuid") != memory.get(
        "device_uuid"
    ):
        raise ValueError(
            "Experimental engine requires a measured memory envelope matching this input/model/settings/device"
            " signature"
        )
    peak = receipt.get("peak_vram_mib")
    if not isinstance(peak, (int, float)) or isinstance(peak, bool) or not 0 < peak <= memory["budget_mib"]:
        raise ValueError("Measured peak VRAM must leave at least 20% device headroom")
    evidence = receipt.get("evidence", {})
    _asset(evidence.get("path", ""), evidence.get("sha256"))


def run_experimental(request: ExperimentalRequest, *, qualify_memory: bool = False) -> dict:
    """Execute in the supplied environment and retain raw evidence on failure."""
    started = time.monotonic()
    plan = plan_experimental(request)
    out = Path(plan["request"]["output_dir"])
    out.mkdir(parents=True, exist_ok=False)
    payload = out / "request.json"
    atomic_json(payload, plan)
    device = gpu_device({"engine_name": "unidock", "engine_options": {"device": request.device}})
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": device,
        "OMP_NUM_THREADS": str(request.cpu),
        "MKL_NUM_THREADS": str(request.cpu),
        "OPENBLAS_NUM_THREADS": str(request.cpu),
        "PYTHONHASHSEED": str(request.seed % (2**32)),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "WANDB_MODE": "disabled",
    }
    env.pop("PYTHONHOME", None)
    env.update(
        PYTHONNOUSERSITE="1",
        PYTHONPATH=plan["assets"]["source_directory"],
        PATH=str(Path(plan["assets"]["python"]).parent) + os.pathsep + env.get("PATH", ""),
    )
    support = plan["assets"].get("surfdock_runtime", {}).get("python_support")
    if support:
        env["PYTHONPATH"] += os.pathsep + support["directory"]
        env["PYTHONDONTWRITEBYTECODE"] = "1"
    if plan["assets"].get("torch_home"):
        env["TORCH_HOME"] = str(Path(plan["assets"]["torch_home"]).resolve())
    command = [plan["assets"]["python"], str(Path(__file__).with_name("experimental_runner.py")), str(payload)]
    result = {
        "job_id": request.job_id,
        "engine": request.engine,
        "experimental": True,
        "scientifically_qualified": False,
        "request_sha256": plan["request_sha256"],
        "command": command,
    }
    try:
        with gpu_owner(device):
            memory = gpu_memory_budget(request.device, headroom=0.30)
            if not qualify_memory:
                check_memory_envelope(plan, memory)
                measured_budget = plan["assets"]["memory_qualification"].get("allocator_budget_mib")
                if not isinstance(measured_budget, (int, float)) or measured_budget <= 0:
                    raise ValueError("Memory receipt must record the qualified allocator budget")
                memory["budget_mib"] = min(memory["budget_mib"], int(measured_budget))
            plan["memory"] = memory
            atomic_json(payload, plan)
            evidence = None
            if qualify_memory:
                from .memory_qualification import run_guarded

                code, evidence = run_guarded(
                    command,
                    log=out / "engine.log",
                    timeout=request.timeout,
                    env=env,
                    memory=memory,
                    evidence_path=out / "memory-evidence.json",
                )
            else:
                code = run_captured(command, log=out / "engine.log", timeout=request.timeout, env=env)
        outcome = out / "outcome.json"
        observed = (
            json.loads(outcome.read_text())
            if outcome.is_file()
            else {"success": False, "error": "External runner produced no outcome manifest"}
        )
        if observed.get("success") and (observed.get("job_id") != request.job_id or not observed.get("poses")):
            raise ValueError("Experimental output identity or pose manifest is incomplete")
        for pose in observed.get("poses", []):
            pose_path = Path(pose["path"]).resolve()
            if (
                not pose_path.is_relative_to(out)
                or not pose_path.is_file()
                or file_digest(pose_path) != pose["sha256"]
            ):
                raise ValueError("Experimental output path/hash validation failed")
        result.update(observed)
        if code:
            result.update(success=False, returncode=code)
        if qualify_memory and result.get("success") and evidence and evidence["success"]:
            result["memory_qualification"] = {
                "signature": plan["memory_signature"],
                "device_uuid": memory["device_uuid"],
                "peak_vram_mib": evidence["peak_incremental_mib"],
                "allocator_budget_mib": memory["budget_mib"],
                "evidence": {
                    "path": str(out / "memory-evidence.json"),
                    "sha256": file_digest(out / "memory-evidence.json"),
                },
            }
        elif qualify_memory and result.get("success"):
            result.update(
                success=False,
                functional_output_available=True,
                error="Memory qualification inconclusive: insufficient sampled GPU activity; no receipt issued",
            )
        result["memory_control"] = (
            "Measured matching envelope; learned-engine allocator limit; no hard whole-device VRAM cap"
        )
    except Exception as exc:
        result.update(success=False, error=str(exc))
    result.update(job_id=request.job_id, engine=request.engine, experimental=True, scientifically_qualified=False)
    result["elapsed"] = time.monotonic() - started
    atomic_json(out / "manifest.json", result)
    return result


def main():
    """Machine-readable preflight/run interface; never acquires external assets."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", help="JSON matching ExperimentalRequest")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--qualify-memory",
        action="store_true",
        help="First real run: Slurm/idle-GPU guard and measured exact-signature receipt",
    )
    args = parser.parse_args()
    request = ExperimentalRequest(**json.loads(Path(args.request).read_text()))
    if args.plan_only and args.qualify_memory:
        parser.error("--plan-only and --qualify-memory are mutually exclusive")
    result = (
        plan_experimental(request)
        if args.plan_only
        else run_experimental(request, qualify_memory=args.qualify_memory)
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if args.plan_only or result.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
