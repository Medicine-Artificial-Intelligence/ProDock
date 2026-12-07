"""Optional learned scores in isolated environments; no default model promotion."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import time

import numpy as np
import pandas as pd
from rdkit import Chem

from prodock.reuse import file_hash, source_identity
from prodock.dock.gpu_common import run_captured
from prodock.dock.runtime import cpu_allocation, gpu_owner, gpu_device
from .core import RescoringResult, _validate_poses, _rank, _protein_pdb

SOURCES = {
    "rtmscore": {
        "url": "https://github.com/sc8668/RTMScore",
        "commit": "3280de1b1041716cba57d5d31b20c43794a0cdba",
        "license": "MIT",
        "method": "rtmscore",
        "units": "likelihood potential",
    },
    "aev_plig": {
        "url": "https://github.com/oxpig/AEV-PLIG",
        "commit": "3ccac4b84d6fc1fb372cb623e705837fbf280f15",
        "license": "BSD-3-Clause",
        "method": "aev_plig_affinity",
        "units": "model affinity prediction",
    },
}


def available_learned_methods():
    """Discover adapters without implying installed weights or measured quality."""
    return [
        {
            "backend": name,
            **record,
            "direction": "max",
            "scientific_status": "experimental_unqualified",
            "role": "affinity_prediction" if name == "aev_plig" else "pose_scoring",
            "external_environment_required": True,
        }
        for name, record in SOURCES.items()
    ]


def _parse_predictions(rows, expected):
    """Backends may omit unsupported inputs, but cannot shift identities."""
    found = {}
    for row in rows:
        token = row["token"]
        if token not in expected or token in found:
            raise ValueError("Unexpected/duplicate learned-score identity")
        value = row["score"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Nonfinite learned score")
        found[token] = float(value)
    return found


class LearnedRescoringPipeline:
    """Explicit RTMScore/AEV-PLIG interface returning normal RescoringResult.

    Dependencies and model weights stay in the supplied external environment.
    ``manifest`` is a qualification/staging receipt with backend, source_commit,
    source_files (repository-relative file -> SHA256), model_files (same), and
    environment_sha256. Every source/model byte is verified before and after use.
    A receipt with hashes does not by itself certify scientific performance.
    """

    def __init__(
        self,
        backend,
        *,
        python_executable,
        repository,
        manifest,
        model_name,
        device="cpu",
        workers=1,
        batch_size=16,
        timeout=600,
        on_error="record",
    ):
        if backend not in SOURCES:
            raise ValueError("Unknown learned scorer")
        if type(workers) is not int or not 1 <= workers <= cpu_allocation():
            raise ValueError("workers exceeds CPU allocation")
        if type(batch_size) is not int or not 1 <= batch_size <= 256:
            raise ValueError("batch_size must be1..256")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        if on_error not in {"record", "raise"}:
            raise ValueError("on_error must be record or raise")
        if device != "cpu" and not str(device).isdigit():
            raise ValueError("device must be cpu or a visible CUDA index")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", model_name):
            raise ValueError("model_name must be a simple identifier")
        self.backend = backend
        self.python = Path(python_executable).expanduser().absolute()
        self.repository = Path(repository).resolve()
        self.manifest = json.loads(Path(manifest).read_text())
        self.model_name = model_name
        self.device = str(device)
        self.workers = workers
        self.batch_size = batch_size
        self.timeout = timeout
        self.on_error = on_error
        if not self.python.is_file():
            raise FileNotFoundError(self.python)
        if (
            self.manifest.get("backend") != backend
            or self.manifest.get("source_commit") != SOURCES[backend]["commit"]
        ):
            raise ValueError("A receipt for the pinned upstream source is required")
        if not re.fullmatch("[0-9a-f]{64}", str(self.manifest.get("environment_sha256", ""))):
            raise ValueError("Environment receipt is required")
        self._verify_assets()

    def _verify_assets(self):
        for section in ["source_files", "model_files"]:
            files = self.manifest.get(section)
            if not isinstance(files, dict) or not files:
                raise ValueError("Missing " + section)
            for name, expected in files.items():
                path = (self.repository / name).resolve()
                if not path.is_relative_to(self.repository) or not path.is_file() or file_hash(path) != expected:
                    raise ValueError("Pinned asset changed/missing: " + name)
        source_python = {str(p.relative_to(self.repository)) for p in self.repository.rglob("*.py")}
        if not source_python <= self.manifest["source_files"].keys():
            raise ValueError("All repository Python sources must be frozen")
        required = (
            {"example/rtmscore.py"}
            if self.backend == "rtmscore"
            else {"process_and_predict.py", "data/PDB_Atom_Keys.csv"}
        )
        if not required <= self.manifest["source_files"].keys():
            raise ValueError("Required interface/resources were not frozen")
        models = (
            {f"trained_models/{self.model_name}"}
            if self.backend == "rtmscore"
            else {
                f"output/trained_models/{self.model_name}.pickle",
                *(f"output/trained_models/{self.model_name}_{i}.model" for i in range(10)),
            }
        )
        if not models <= self.manifest["model_files"].keys():
            raise ValueError("Selected model/ensemble is incomplete")

    def rescore(self, poses, receptors, *, pool_engines=False):
        started = time.monotonic()
        frame = _validate_poses(poses)
        self._verify_assets()
        metadata = SOURCES[self.backend]
        records = []
        calls = []
        input_hashes = {}
        provenance = {
            "backend": self.backend,
            "source": metadata,
            "manifest": self.manifest,
            "python_executable": str(self.python),
            "python_sha256": file_hash(self.python),
            "adapter_source_sha256": source_identity(Path(__file__).parent),
            "scientific_status": "experimental_unqualified",
            "training_exposure": "unknown",
            "score_role": "affinity_prediction" if self.backend == "aev_plig" else "pose_scoring",
            "pool_engines": pool_engines,
            "batch_size": self.batch_size,
            "workers": self.workers,
            "device": self.device,
            "calls": calls,
            "coordinate_policy": "original molecules unchanged; SDF serialization checked at0.00011A",
        }
        gpu = (
            None
            if self.device == "cpu"
            else gpu_device({"engine_name": "gnina", "engine_options": {"device": int(self.device)}})
        )
        with gpu_owner(gpu), tempfile.TemporaryDirectory(prefix="prodock-learned-score-") as temporary:
            root = Path(temporary)
            for receptor_id, group in frame.groupby("receptor_id", sort=False):
                spec = receptors[receptor_id]
                receptor = Path(spec["pdb"] if isinstance(spec, dict) else spec).resolve()
                if self.backend == "rtmscore" and (
                    not isinstance(spec, dict) or not spec.get("pocket_definition")
                ):
                    raise ValueError("RTMScore requires a precomputed pocket PDB and explicit pocket_definition")
                _protein_pdb(receptor)
                input_hashes[str(receptor)] = file_hash(receptor)
                for offset in range(0, len(group), self.batch_size):
                    batch = group.iloc[offset : offset + self.batch_size]
                    work = root / str(len(calls))
                    work.mkdir()
                    pdb = work / "receptor.pdb"
                    shutil.copyfile(receptor, pdb)
                    requests = []
                    mapping = {}
                    for row in batch.to_dict("records"):
                        token = "p" + hashlib.sha256(row["pose_id"].encode()).hexdigest()
                        sdf = work / (token + ".sdf")
                        mol = Chem.Mol(row["mol"])
                        mol.SetProp("_Name", token)
                        with Chem.SDWriter(str(sdf)) as writer:
                            writer.write(mol)
                        restored = Chem.SDMolSupplier(str(sdf), removeHs=False)[0]
                        if restored is None or not np.allclose(
                            restored.GetConformer().GetPositions(),
                            mol.GetConformer().GetPositions(),
                            atol=0.00011,
                            rtol=0,
                        ):
                            raise ValueError("SDF serialization changed coordinates beyond declared precision")
                        requests.append({"token": token, "sdf": str(sdf), "pdb": str(pdb)})
                        mapping[token] = row
                    request = {
                        "backend": self.backend,
                        "repository": str(self.repository),
                        "model_name": self.model_name,
                        "device": self.device,
                        "workers": self.workers,
                        "batch_size": self.batch_size,
                        "inputs": requests,
                    }
                    request_path = work / "request.json"
                    request_path.write_text(json.dumps(request) + "\n")
                    command = [
                        str(self.python),
                        str(Path(__file__).with_name("_learned_worker.py")),
                        str(request_path),
                    ]
                    call = {
                        "pose_ids": list(batch.pose_id),
                        "command": command,
                        "input_hashes": {
                            Path(p).name: file_hash(p) for r in requests for p in (r["sdf"], r["pdb"])
                        },
                    }
                    begin = time.monotonic()
                    found = {}
                    error = None
                    try:
                        env = {
                            **os.environ,
                            "PYTHONNOUSERSITE": "1",
                            "OMP_NUM_THREADS": str(self.workers),
                            "MKL_NUM_THREADS": str(self.workers),
                            "OPENBLAS_NUM_THREADS": "1",
                        }
                        code = run_captured(command, log=work / "worker.log", timeout=self.timeout, env=env)
                        call["return_code"] = code
                        if code:
                            raise RuntimeError("Learned-score worker exited" + str(code))
                        if any(
                            file_hash(p) != call["input_hashes"][Path(p).name]
                            for r in requests
                            for p in (r["sdf"], r["pdb"])
                        ):
                            raise ValueError("Scorer modified supplied pose/receptor coordinates")
                        response = json.loads((work / "response.json").read_text())
                        if response.get("environment_sha256") != self.manifest["environment_sha256"]:
                            raise ValueError("Scorer environment differs from frozen dependency receipt")
                        found = _parse_predictions(response["scores"], mapping)
                        call["backend_versions"] = response.get("versions", {})
                    except Exception as exc:
                        error = repr(exc)
                        if self.on_error == "raise":
                            raise
                    call["seconds"] = time.monotonic() - begin
                    call["log_tail"] = (
                        (work / "worker.log").read_text(errors="replace")[-6000:]
                        if (work / "worker.log").exists()
                        else ""
                    )
                    calls.append(call)
                    for token, row in mapping.items():
                        records.append({
                            **{k: row[k] for k in ("pose_id", "receptor_id", "ligand_id", "engine")},
                            "method": metadata["method"],
                            "direction": "max",
                            "units": metadata["units"],
                            "score": found.get(token),
                            "status": "ok" if token in found else "failed",
                            "error": None if token in found else error or "Backend omitted this pose",
                        })
        self._verify_assets()
        if file_hash(self.python) != provenance["python_sha256"]:
            raise ValueError("Python interpreter changed during scoring")
        if any(file_hash(path) != expected for path, expected in input_hashes.items()):
            raise ValueError("Receptor input changed during scoring")
        provenance.update(
            receptor_hashes=input_hashes,
            complete_seconds=time.monotonic() - started,
            receptor_specs={str(k): v if isinstance(v, dict) else str(v) for k, v in receptors.items()},
            model_representation=(
                "explicit protein pocket residue graph"
                if self.backend == "rtmscore"
                else (
                    "heavy ATOM receptor features from published atom-key table; non-protein HETATM features not"
                    " represented"
                )
            ),
        )
        return RescoringResult(frame, _rank(pd.DataFrame(records), pool_engines), provenance)
