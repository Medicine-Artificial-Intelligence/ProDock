"""Fixed-pose GNINA CNN rescoring; original coordinates, scores and ranks survive.

The Linux installation supplies GNINA 1.3.3. An explicit executable path takes precedence.
One input pose per invocation makes correspondence independent of output order.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import uuid

import pandas as pd
from rdkit import Chem

from ..dock.gnina_executable import find_gnina


class RescoringError(RuntimeError):
    """An incomplete or invalid scoring run; no database result is committed."""


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_scores(log):
    result = {}
    for label, key in [
        ("CNNscore", "gnina_cnnscore"),
        ("CNNaffinity", "gnina_cnnaffinity"),
        ("Affinity", "gnina_affinity"),
    ]:
        matches = re.findall(r"^\s*" + label + r":\s*(\S+)", log, re.MULTILINE)
        if len(matches) != 1:
            raise RescoringError(f"Expected exactly one {label}, got {len(matches)}")
        try:
            value = float(matches[0])
        except ValueError as exc:
            raise RescoringError(f"Invalid {label}: {matches[0]}") from exc
        if not math.isfinite(value):
            raise RescoringError(f"Nonfinite {label}")
        result[key] = value
    if not 0 <= result["gnina_cnnscore"] <= 1:
        raise RescoringError("CNNscore outside [0, 1]")
    return result


def _gpu_options(gpu, gpu_device):
    if not isinstance(gpu, bool):
        raise ValueError("gpu must be a boolean")
    if gpu_device is not None:
        if isinstance(gpu_device, bool) or not isinstance(gpu_device, int) or gpu_device < 0:
            raise ValueError("gpu_device must be a nonnegative integer or None")
        if not gpu:
            raise ValueError("gpu_device requires gpu=True")
    return (0 if gpu_device is None else gpu_device) if gpu else None


def _check_gpu_execution(stdout, stderr):
    # GNINA can report success after silently falling back to CPU. Reject its
    # explicit fallback diagnostics when the caller requested GPU execution.
    if re.search(
        r"no\s+(?:CUDA[- ]capable\s+)?GPU\s+(?:detected|available)|falling back to CPU|using CPU mode",
        stdout + "\n" + stderr,
        re.I,
    ):
        raise RescoringError("GPU requested but GNINA reported CPU fallback or no GPU")


class GninaRescorer:
    """Rescore existing rigid-receptor poses, then rank by descending CNNscore.

    ``cnn`` selects a GNINA built-in model/ensemble. None uses that executable's
    default; its version and SHA256 are recorded. CPU is the default. No search,
    minimization, coordinate fitting or raw-score averaging is performed.
    """

    def __init__(
        self,
        executable="gnina",
        *,
        cnn=None,
        cpu=1,
        gpu=False,
        gpu_device=None,
        seed=42,
        timeout=300,
        batch_size=1,
        reuse_cache_dir=None,
        execution_log_dir=None,
        execution_output_limit_bytes=None,
    ):
        found = find_gnina(executable)
        if not found:
            raise FileNotFoundError(f"GNINA executable not found: {executable}")
        if isinstance(cpu, bool) or not isinstance(cpu, int) or cpu < 1:
            raise ValueError("cpu must be a positive integer")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        if cnn is not None and (not isinstance(cnn, str) or not cnn or cnn.startswith("-")):
            raise ValueError("cnn must be one built-in GNINA model name")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**31:
            raise ValueError("seed must be a nonnegative 32-bit signed integer")
        self.executable = str(Path(found).resolve())
        self.gpu_device = _gpu_options(gpu, gpu_device)
        self.cnn, self.cpu, self.gpu = cnn, cpu, gpu
        self.seed, self.timeout = seed, timeout
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.batch_size = batch_size
        self.reuse_cache_dir = reuse_cache_dir
        if execution_output_limit_bytes is not None and (
            isinstance(execution_output_limit_bytes, bool)
            or not isinstance(execution_output_limit_bytes, int)
            or execution_output_limit_bytes < 1
        ):
            raise ValueError("execution_output_limit_bytes must be a positive integer or None")
        self.execution_log_dir = execution_log_dir
        self.execution_output_limit_bytes = execution_output_limit_bytes
        self.execution_calls = []

    def _run(self, args):
        from ._scorer_execution import capture_scorer
        from ..dock.runtime import gpu_device

        device = gpu_device(
            {"engine_name": "gnina", "engine_options": {"no_gpu": not self.gpu, "device": self.gpu_device or 0}}
        )
        try:
            code, stdout, stderr = capture_scorer(
                [self.executable, *args],
                timeout=self.timeout,
                device=device,
                log_directory=self.execution_log_dir,
                calls=self.execution_calls,
                output_limit_bytes=self.execution_output_limit_bytes,
            )
        except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            raise RescoringError(f"GNINA execution failed: {exc}") from exc
        if code:
            raise RescoringError(f"GNINA exit {code}: {stderr[-2000:]} {stdout[-2000:]}")
        return stdout, stderr

    def rescore(self, poses, receptors, *, pool_engines=False):
        """Return a new DataFrame with scores and ranks, leaving inputs untouched.

        Required columns: pose_id (unique), receptor_id, ligand_id, engine, mol.
        receptors maps receptor_id to prepared rigid-receptor PDB/PDBQT files.
        Every mol must have one finite 3D conformer in the receptor frame.
        Ranks are per receptor/ligand/engine unless pool_engines=True explicitly.
        Ties resolve by pose_id. Failure aborts the entire call.
        Provenance is available in result.attrs['gnina_provenance'].
        """
        frame = poses.copy(deep=True)
        required = ["pose_id", "receptor_id", "ligand_id", "engine", "mol"]
        if frame.empty or any(key not in frame for key in required):
            raise ValueError(f"Nonempty poses must contain {required}")
        if any(str(key).startswith("gnina_") for key in frame.columns):
            raise ValueError("Input already contains gnina_* columns; pass original poses")
        for key in required[:-1]:
            if not frame[key].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
                raise ValueError(f"{key} must contain nonempty strings")
        if frame.pose_id.duplicated().any():
            raise ValueError("pose_id must be unique")
        paths = {key: Path(receptors[key]).resolve() for key in frame.receptor_id.unique()}
        for path in paths.values():
            if not path.is_file() or path.suffix.lower() not in {".pdb", ".pdbqt"}:
                raise ValueError(f"Expected prepared receptor PDB/PDBQT: {path}")
        for mol in frame.mol:
            if mol is None or not mol.GetNumHeavyAtoms() or mol.GetNumConformers() != 1:
                raise ValueError("Each pose needs heavy atoms and exactly one conformer")
            conf = mol.GetConformer()
            if not conf.Is3D() or not all(math.isfinite(v) for xyz in conf.GetPositions() for v in xyz):
                raise ValueError("Pose coordinates must be finite and marked 3D")
        from ._execution_identity import ExecutableIdentity

        executable_identity = ExecutableIdentity(self.executable)
        execution_start = len(self.execution_calls)
        provenance = {
            "run_id": uuid.uuid4().hex,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "executable": self.executable,
            "executable_sha256": executable_identity.sha256,
            "version": "\n".join(self._run(["--version"])).strip(),
            "cnn": self.cnn or "executable_default",
            "cpu": self.cpu,
            "gpu": self.gpu,
            "seed": self.seed,
            "score_only": True,
            "gpu_device": self.gpu_device,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cnn_scoring": "rescore",
            "pool_engines": pool_engines,
            "ranking": "CNNscore descending, pose_id ascending for ties",
            "receptors": {key: {"path": str(path), "sha256": _sha256(path)} for key, path in paths.items()},
            "poses": {},
        }
        if self.batch_size > 1 or self.reuse_cache_dir:
            from .gnina_batch import score_rows

            values, details, calls = score_rows(
                self, frame.to_dict("records"), paths, _executable_identity=executable_identity
            )
            scores = [values[pid] for pid in frame.pose_id]
            provenance["poses"] = details
            provenance["calls"] = calls
            provenance["batch_size"] = self.batch_size
        else:
            scores = []
            with tempfile.TemporaryDirectory(prefix="prodock-gnina-") as work:
                # A private receptor snapshot prevents concurrent source changes
                # from mixing receptor versions within one scoring run.
                snapshots = {}
                for i, (key, path) in enumerate(paths.items()):
                    target = Path(work) / f"receptor-{i}{path.suffix}"
                    shutil.copyfile(path, target)
                    if _sha256(target) != provenance["receptors"][key]["sha256"]:
                        raise RescoringError("Receptor changed while snapshotting")
                    snapshots[key] = target
                for row in frame.to_dict("records"):
                    ligand = Path(work) / "pose.sdf"
                    with Chem.SDWriter(str(ligand)) as writer:
                        writer.write(row["mol"])
                    args = [
                        "--receptor",
                        str(snapshots[row["receptor_id"]]),
                        "--ligand",
                        str(ligand),
                        "--score_only",
                        "--cnn_scoring",
                        "rescore",
                        "--cpu",
                        str(self.cpu),
                        "--seed",
                        str(self.seed),
                    ]
                    if not self.gpu:
                        args.append("--no_gpu")
                    else:
                        args.extend(["--device", str(self.gpu_device)])
                    if self.cnn:
                        args.extend(["--cnn", self.cnn])
                    input_hash = _sha256(ligand)
                    try:
                        executable_identity.validate()
                        stdout, stderr = self._run(args)
                        executable_identity.validate()
                        if self.gpu:
                            _check_gpu_execution(stdout, stderr)
                        values = _parse_scores(stdout)
                    except RescoringError as exc:
                        raise RescoringError(f"Pose {row['pose_id']}: {exc}") from exc
                    scores.append(values)
                    provenance["poses"][row["pose_id"]] = {
                        "input_sdf_sha256": input_hash,
                        "command": [self.executable, *args],
                        "stdout": stdout,
                        "stderr": stderr,
                    }
        executable_identity.finish()
        provenance["execution_calls"] = self.execution_calls[execution_start:]
        for key in ("gnina_cnnscore", "gnina_cnnaffinity", "gnina_affinity"):
            frame[key] = [score[key] for score in scores]
        group = ["receptor_id", "ligand_id"] + ([] if pool_engines else ["engine"])
        frame = frame.sort_values(
            group + ["gnina_cnnscore", "pose_id"], ascending=[True] * len(group) + [False, True]
        ).reset_index(drop=True)
        frame["gnina_rank"] = frame.groupby(group, sort=False).cumcount() + 1
        frame["gnina_run_id"] = provenance["run_id"]
        frame.attrs["gnina_provenance"] = provenance
        return frame

    def rescore_database(self, database, receptors, *, pool_engines=False, **filters):
        """Score selected PoseDatabase poses and atomically append a result run.

        Filters are PoseDatabase.query_poses filters. Original pose/score rows
        are never updated. Repeated calls retain distinct runs. Only selected
        poses participate in ranking. Missing/error scores abort before writes.
        """
        if {"as_dataframe", "include_mol", "include_interactions"} & filters.keys():
            raise ValueError("Result-shaping query filters are not supported")

        def snapshot():
            return {
                p.pose_db_id: tuple(
                    tuple(row)
                    for row in database.connection.execute(
                        "SELECT p.*, s.* FROM poses p LEFT JOIN pose_scores s "
                        "ON s.pose_db_id=p.pose_db_id WHERE p.pose_db_id=?",
                        (p.pose_db_id,),
                    )
                )
                for p in records
            }

        # Read molecules and their stored rows from the same SQLite snapshot.
        with database._transaction():
            records = database.query_poses(**filters)
            before = snapshot()
        frame = pd.DataFrame(
            [
                dict(
                    pose_id=p.pose_key,
                    pose_db_id=p.pose_db_id,
                    receptor_id=p.receptor_id,
                    ligand_id=p.ligand_id,
                    engine=p.engine,
                    pose_rank=p.pose_rank,
                    affinity=p.affinity,
                    mol=p.mol,
                )
                for p in records
            ]
        )
        result = self.rescore(frame, receptors, pool_engines=pool_engines)
        provenance = result.attrs["gnina_provenance"]
        provenance["database_source_sha256"] = {
            str(key): hashlib.sha256(repr(value).encode()).hexdigest() for key, value in before.items()
        }
        # Use the existing nested-safe savepoint helper, not a connection context
        # manager which could accidentally commit a caller-owned transaction.
        with database._transaction():
            if snapshot() != before:
                raise RescoringError("Selected database poses or original scores changed during rescoring")
            conn = database.connection
            conn.execute("""CREATE TABLE IF NOT EXISTS gnina_rescore_runs (
                run_id TEXT PRIMARY KEY, provenance_json TEXT NOT NULL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS gnina_rescore_scores (
                run_id TEXT NOT NULL REFERENCES gnina_rescore_runs(run_id) ON DELETE CASCADE,
                pose_db_id INTEGER NOT NULL REFERENCES poses(pose_db_id) ON DELETE CASCADE,
                cnnscore REAL NOT NULL, cnnaffinity REAL NOT NULL, affinity REAL NOT NULL,
                cnn_rank INTEGER NOT NULL, PRIMARY KEY(run_id, pose_db_id))""")
            conn.execute(
                "INSERT INTO gnina_rescore_runs VALUES (?, ?)",
                (provenance["run_id"], json.dumps(provenance, allow_nan=False)),
            )
            conn.executemany(
                "INSERT INTO gnina_rescore_scores VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        provenance["run_id"],
                        int(r.pose_db_id),
                        r.gnina_cnnscore,
                        r.gnina_cnnaffinity,
                        r.gnina_affinity,
                        int(r.gnina_rank),
                    )
                    for r in result.itertuples()
                ],
            )
        return result


def main(argv=None):
    """CLI for one ligand's saved SDF pose ensemble against one receptor."""
    parser = argparse.ArgumentParser(description="GNINA fixed-pose CNN rescoring (no docking)")
    parser.add_argument("--poses", required=True, help="SDF containing poses of ONE ligand")
    parser.add_argument("--receptor", required=True)
    parser.add_argument("--ligand-id", required=True)
    parser.add_argument("--receptor-id", required=True)
    parser.add_argument("--engine", required=True, help="Original docking engine")
    parser.add_argument("--output-dir", required=True, help="New directory; existing paths refused")
    parser.add_argument("--gnina", default="gnina")
    parser.add_argument("--cnn")
    parser.add_argument("--cpu", type=int, default=1)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--gpu-device", type=int, help="CUDA-visible device index; requires --gpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--reuse-cache-dir")
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args(argv)
    destination = Path(args.output_dir).resolve()
    if destination.exists():
        parser.error("output directory already exists")
    source = Path(args.poses).resolve()
    source_hash = _sha256(source)
    mols = list(Chem.SDMolSupplier(str(source), removeHs=False))
    rows = [
        dict(
            pose_id=f"pose-{i:06d}",
            receptor_id=args.receptor_id,
            ligand_id=args.ligand_id,
            engine=args.engine,
            pose_rank=i,
            mol=mol,
        )
        for i, mol in enumerate(mols, 1)
    ]
    scorer = GninaRescorer(
        args.gnina,
        cnn=args.cnn,
        cpu=args.cpu,
        gpu=args.gpu,
        gpu_device=args.gpu_device,
        timeout=args.timeout,
        batch_size=args.batch_size,
        reuse_cache_dir=args.reuse_cache_dir,
    )
    result = scorer.rescore(pd.DataFrame(rows), {args.receptor_id: args.receptor})
    if _sha256(source) != source_hash:
        raise RescoringError("Source SDF changed during run")
    result.attrs["gnina_provenance"]["source_sdf"] = {"path": str(source), "sha256": source_hash}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        staged = Path(work) / "result"
        staged.mkdir()
        result.drop(columns="mol").to_csv(staged / "scores.csv", index=False)
        (staged / "provenance.json").write_text(json.dumps(result.attrs["gnina_provenance"], indent=2) + "\n")
        with Chem.SDWriter(str(staged / "ranked.sdf")) as writer:
            for row in result.to_dict("records"):
                mol = Chem.Mol(row["mol"])
                for key, value in row.items():
                    if key.startswith("gnina_"):
                        mol.SetProp(key, str(value))
                mol.SetProp("gnina_source_pose_id", row["pose_id"])
                mol.SetProp("gnina_source_pose_rank", str(row["pose_rank"]))
                writer.write(mol)
        staged.rename(destination)
    print(f"Rescored {len(result)} poses; results: {destination}")


if __name__ == "__main__":
    main()
