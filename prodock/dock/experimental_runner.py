"""Standalone child entry point; executed by the external engine's interpreter.

This file intentionally imports no ProDock modules, keeping learned-engine
dependencies out of the MIT core environment. Scientific parsing runs here only.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
import runpy
import math
import subprocess
import sys
import traceback


def digest(path):
    with open(path, "rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
        return result.hexdigest()


def verify_python_support(record):
    """Check an exact private runtime dependency inventory without importing it."""
    if not isinstance(record, dict) or set(record) != {"directory", "manifest"}:
        raise ValueError("SurfDock Python support requires an isolated directory and manifest")
    root = Path(record["directory"])
    manifest = record["manifest"]
    if (
        not isinstance(manifest, dict)
        or set(manifest) != {"path", "sha256"}
        or root.resolve() != root
        or not root.is_dir()
        or root.is_symlink()
    ):
        raise ValueError("Invalid SurfDock Python support directory or manifest")
    path = Path(manifest["path"])
    if (
        not path.is_file()
        or path.is_symlink()
        or path.stat().st_size > 262144
        or digest(path) != manifest["sha256"]
    ):
        raise ValueError("SurfDock Python support manifest is missing or changed")
    want = json.loads(path.read_bytes())
    paths = list(root.rglob("*"))
    if any(p.is_symlink() or p.resolve() != p for p in paths):
        raise ValueError("SurfDock Python support files escaped their isolated directory")
    actual = {p.relative_to(root).as_posix(): digest(p) for p in paths if p.is_file()}
    if not actual or actual != want:
        raise ValueError("SurfDock Python support file inventory changed")
    return str(root)


def verify_unchanged(plan):
    request, assets = plan["request"], plan["assets"]
    for name, expected in plan["files"].items():
        path = Path(request[name])
        current = (
            {str(p.relative_to(path)): digest(p) for p in sorted(path.rglob("*")) if p.is_file()}
            if isinstance(expected, dict)
            else digest(path)
        )
        if current != expected:
            raise RuntimeError(f"Experimental input changed during inference: {name}")
    code = Path(assets["source_directory"])
    source_files = assets["source_files"]
    if {str(p.relative_to(code)) for p in code.rglob("*.py") if ".git" not in p.relative_to(code).parts} - set(
        source_files
    ):
        raise RuntimeError("Unrecorded Python source appeared during inference")
    for name, expected in source_files.items():
        if digest(code / name) != expected:
            raise RuntimeError(f"Experimental source changed during inference: {name}")
    for name, record in assets.get("models", {}).items():
        if digest(record["path"]) != record["sha256"]:
            raise RuntimeError(f"Experimental model changed during inference: {name}")
    runtime = assets.get("surfdock_runtime")
    if runtime:
        for record in (runtime["entrypoint"], *runtime["lookup_tables"].values()):
            if digest(record["path"]) != record["sha256"]:
                raise RuntimeError(f"SurfDock runtime changed during inference: {record['path']}")
        if "python_support" in runtime:
            verify_python_support(runtime["python_support"])
    if assets.get("executable") and digest(assets["executable"]) != assets["binary_sha256"]:
        raise RuntimeError("Experimental executable changed during inference")


def audit_native_ligand(raw_path, prepared_path, output):
    """Independent pre-inference native preparation audit in the engine env."""
    from rdkit import Chem

    def one(path):
        molecules = list(Chem.SDMolSupplier(str(path), removeHs=False))
        if len(molecules) != 1 or molecules[0] is None:
            raise ValueError("Native preparation audit requires one valid parent per SDF")
        return molecules[0]

    raw, prepared = one(raw_path), one(prepared_path)
    params = Chem.RemoveHsParameters()
    params.removeIsotopes = False

    def graph(mol):
        mol = Chem.RemoveHs(Chem.Mol(mol), params)
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

    if graph(raw) != graph(prepared):
        raise ValueError("Native preparation altered charge, isotope, stereo or molecular graph")
    if (
        prepared.GetNumConformers() != 1
        or not prepared.GetConformer().Is3D()
        or not all(math.isfinite(float(v)) for row in prepared.GetConformer().GetPositions() for v in row)
    ):
        raise ValueError("Native preparation requires one finite 3D conformer")
    geometric = Chem.Mol(prepared)
    Chem.AssignStereochemistryFrom3D(geometric, replaceExistingTags=True)
    target, query = Chem.RemoveHs(geometric, params), Chem.RemoveHs(Chem.Mol(raw), params)
    if target.GetNumAtoms() != query.GetNumAtoms() or not target.HasSubstructMatch(query, useChirality=True):
        raise ValueError("Native prepared coordinates contradict frozen stereochemistry")
    receipt = {
        "raw_graph": {"path": str(Path(raw_path).resolve()), "sha256": digest(raw_path)},
        "prepared_ligand": {"path": str(Path(prepared_path).resolve()), "sha256": digest(prepared_path)},
        "graph_preserved": True,
        "finite_3d": True,
        "specified_stereo_preserved": True,
        "coordinate_provenance": (
            "Supplied by the frozen raw-input lineage; this audit checks graph and prepared geometry"
        ),
    }
    Path(output).write_text(json.dumps(receipt, indent=2) + "\n")


def main(payload_path):
    plan = json.loads(Path(payload_path).read_text())
    request, assets = plan["request"], plan["assets"]
    verify_unchanged(plan)
    out = Path(request["output_dir"])
    raw = out / "raw"
    raw.mkdir()
    job_token = hashlib.sha256(request["job_id"].encode()).hexdigest()[:24]
    engine = request["engine"]
    models = {key: value["path"] for key, value in assets.get("models", {}).items()}
    from rdkit import Chem

    def graph(path, require_coordinates=False):
        mols = [m for m in Chem.SDMolSupplier(str(path), removeHs=False)]
        if len(mols) != 1 or mols[0] is None:
            raise ValueError("Experimental input/output must contain exactly one valid parent graph")
        if require_coordinates and (
            mols[0].GetNumConformers() != 1
            or not all(math.isfinite(float(v)) for row in mols[0].GetConformer().GetPositions() for v in row)
        ):
            raise ValueError("Experimental pose must contain finite coordinates")
        params = Chem.RemoveHsParameters()
        params.removeIsotopes = False
        mol = Chem.RemoveHs(mols[0], params)
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

    input_graph = graph(request.get("ligand_reference") or request["ligand"])
    if engine == "unidock2-constrained":
        if graph(request["ligand"]) != input_graph:
            raise ValueError("Constrained ligand and its parent graph reference disagree")
        graph(request["reference_sdf"], require_coordinates=True)
    if engine.startswith("unidock2"):
        config = {
            "Required": {
                "receptor": request["receptor"],
                "ligand": request["ligand"],
                "center": request["center"],
            },
            "Settings": {"box_size": request["size"]},
            "Preprocessing": {"covalent_ligand": False, "compute_center": False},
            "Hardware": {"n_cpu": request["cpu"], "max_gpu_memory": int(plan["memory"]["budget_mib"])},
        }
        if engine.endswith("constrained"):
            config["Preprocessing"].update(
                template_docking=True,
                reference_sdf_file_name=request["reference_sdf"],
                core_atom_mapping_dict_list=[request["atom_mapping"]],
            )
        conf = out / "unidock2-config.json"
        conf.write_text(json.dumps(config))  # JSON is a valid YAML document.
        command = [
            assets["executable"],
            "docking",
            "--config",
            str(conf),
            "-o",
            str(raw / "poses.sdf"),
            "--seed",
            str(request["seed"]),
            "--gpu_device_id",
            "0",
            "--search_mode",
            "free",
        ]
        for key, value in request["options"].items():
            command += ["--" + key, str(value)]
        subprocess.run(command, check=True)
        # A UD2LIG library must represent one requested parent. Split pose
        # records only; graph validation below rejects other identities.
        supplier = Chem.SDMolSupplier(str(raw / "poses.sdf"), removeHs=False)
        predicted = []
        for rank, molecule in enumerate(supplier, 1):
            if molecule is None:
                raise ValueError("UniDock2 emitted an invalid SDF record")
            path = raw / f"rank{rank}.sdf"
            with Chem.SDWriter(str(path)) as writer:
                writer.write(molecule)
            predicted.append(path)
    else:
        import numpy as np
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Experimental learned engine requires exactly one visible CUDA GPU")
        random.seed(request["seed"])
        np.random.seed(request["seed"] % (2**32))
        torch.manual_seed(request["seed"])
        torch.cuda.manual_seed_all(request["seed"])
        torch.set_num_threads(request["cpu"])
        torch.cuda.set_per_process_memory_fraction(plan["memory"]["budget_mib"] / plan["memory"]["total_mib"], 0)
        code = Path(assets["source_directory"])
        os.chdir(code)
        sys.path.insert(0, str(code))
        import yaml

        confidence_config = yaml.safe_load(Path(models["confidence_config"]).read_text())
        if confidence_config.get("transfer_weights"):
            original = Path(confidence_config["original_model_dir"]).resolve() / "model_parameters.yml"
            if models.get("confidence_original_config") != str(original):
                raise ValueError("Transferred confidence model requires a pinned confidence_original_config asset")
        if engine == "diffdock-l":
            config = yaml.safe_load(Path(models["inference_config"]).read_text())
            # Upstream config overrides CLI fields; make the merged config
            # explicit so paths/IDs/sample settings cannot be ignored.
            config.update(
                model_dir=str(Path(models["score_checkpoint"]).parent),
                ckpt=Path(models["score_checkpoint"]).name,
                confidence_model_dir=str(Path(models["confidence_checkpoint"]).parent),
                confidence_ckpt=Path(models["confidence_checkpoint"]).name,
                protein_path=request["receptor"],
                ligand_description=request["ligand"],
                protein_sequence=None,
                protein_ligand_csv=None,
                complex_name=job_token,
                out_dir=str(raw),
                gnina_minimize=False,
                gnina_full_dock=False,
                **request["options"],
            )
            conf = out / "diffdock-config.json"
            conf.write_text(json.dumps(config))
            sys.argv = ["inference", "--config", str(conf)]
            runpy.run_module("inference", run_name="__main__")
            predicted = sorted(
                (raw / job_token).glob("rank*_confidence*.sdf"),
                key=lambda p: int(re.search(r"rank(\d+)", p.name).group(1)),
            )
        else:
            runtime = assets.get("surfdock_runtime")
            entrypoint = code / "inference_accelerate.py"
            if runtime:
                entrypoint = Path(runtime["entrypoint"]["path"])
                os.environ["precomputed_arrays"] = str(Path(runtime["lookup_tables"][".p.npy"]["path"]).parent)
            inputs = out / "surfdock-input.csv"
            fields = [
                "protein_path",
                "pocket_path",
                "ligand_path",
                "ref_ligand",
                "protein_surface",
                "pocket_center",
            ]
            with inputs.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerow(
                    dict(
                        zip(
                            fields,
                            [
                                request["receptor"],
                                request["pocket"],
                                request["ligand"],
                                request["ligand"],
                                request["surface"],
                                ",".join(map(str, request["center"])),
                            ],
                        )
                    )
                )
            command = [
                "inference_accelerate.py",
                "--data_csv",
                str(inputs),
                "--model_dir",
                str(Path(models["score_checkpoint"]).parent),
                "--ckpt",
                Path(models["score_checkpoint"]).name,
                "--confidence_model_dir",
                str(Path(models["confidence_checkpoint"]).parent),
                "--confidence_ckpt",
                Path(models["confidence_checkpoint"]).name,
                "--esm_embeddings_path",
                request["esm_embeddings"],
                "--out_dir",
                str(raw),
                "--save_docking_result",
                "--inference_mode",
                "Screen",
                "--head_index",
                "0",
                "--tail_index",
                "1",
                "--random_seed",
                str(request["seed"]),
                "--num_cpu",
                str(request["cpu"]),
                "--num_workers",
                "0",
                "--num_process",
                str(request["cpu"]),
                "--project",
                "prodock-experimental",
                "--run_name",
                job_token,
            ]
            for key, value in request["options"].items():
                command += ["--" + key, str(value)]
            if runtime:
                command.extend(["--cache_path", str(out / "dataset-cache")])
            sys.argv = command
            runpy.run_path(str(entrypoint), run_name="__main__")

            def native_rank(path):
                return int(re.search(r"_rank_(\d+)", path.name).group(1))

            predicted = sorted(raw.glob("SurfDock_docking_result/*/*_rank_*_confidence_*.sdf"), key=native_rank)
            if runtime and [native_rank(path) for path in predicted] != list(
                range(1, request["options"].get("save_docking_result_number", 1) + 1)
            ):
                raise ValueError("SurfDock did not publish the exact requested native pose ranks")
    if not predicted:
        raise RuntimeError("External engine emitted no identifiable pose files")
    poses = []
    for rank, path in enumerate(predicted, 1):
        if graph(path, require_coordinates=True) != input_graph:
            raise ValueError(f"Output changed parent charge, isotope, stereochemistry or graph: {path}")
        poses.append({
            "pose_id": f"{request['job_id']}:pose:{rank}",
            "rank": rank,
            "path": str(path),
            "sha256": digest(path),
        })
    # Mutation checks and their IO cost are included in the end-to-end runtime.
    verify_unchanged(plan)
    return {
        "success": True,
        "job_id": request["job_id"],
        "poses": poses,
        "seed": request["seed"],
        "chemistry_identity": "charge/isotope/stereo/graph verified; no coordinate-quality claim",
        "pocket_definition": request.get("pocket_definition"),
        "experimental": True,
        "scientifically_qualified": False,
        "seed_contract": (
            "Explicit engine/Python/NumPy/Torch seed; upstream conformer generation and CUDA determinism remain"
            " unqualified"
        ),
    }


if __name__ == "__main__":
    if sys.argv[1:2] == ["--audit-native-ligand"]:
        audit_native_ligand(*sys.argv[2:5])
        raise SystemExit(0)
    payload = Path(sys.argv[1]).resolve()
    output = Path(json.loads(payload.read_text())["request"]["output_dir"]) / "outcome.json"
    try:
        outcome = main(payload)
        status = 0
    except BaseException as exc:
        outcome = {"success": False, "error": str(exc), "traceback": traceback.format_exc()}
        status = 1
    output.write_text(json.dumps(outcome, indent=2) + "\n")
    sys.exit(status)
