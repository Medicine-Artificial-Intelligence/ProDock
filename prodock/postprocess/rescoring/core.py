"""Independent adapters; external scientific engines remain optional dependencies.

No engine is downloaded, no model is trained, and no coordinates are optimized.
All scores are associated with a single input pose per command. Numeric outputs
are not interchangeable across scoring methods; consensus uses within-group ranks.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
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
import time
import uuid
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd
from rdkit import Chem

from ..gnina_rescore import (
    RescoringError,
    _parse_scores,
    _sha256,
    _gpu_options,
    _check_gpu_execution,
)


@dataclass(frozen=True)
class Method:
    name: str
    backend: str
    direction: str
    units: str
    source: str


_METHODS = {
    m.name: m
    for m in [
        Method(
            "gnina_cnnscore",
            "gnina",
            "max",
            "unitless",
            "https://github.com/gnina/gnina",
        ),
        Method(
            "gnina_cnnaffinity",
            "gnina",
            "max",
            "predicted pK",
            "https://github.com/gnina/gnina",
        ),
        Method(
            "gnina_affinity",
            "gnina",
            "min",
            "kcal/mol",
            "https://github.com/gnina/gnina",
        ),
        *[
            Method(n, "empirical", "min", "kcal/mol", "https://github.com/gnina/gnina")
            for n in [
                "vina",
                "vinardo",
                "ad4_scoring",
                "dkoes_fast",
                "dkoes_scoring",
                "dkoes_scoring_old",
            ]
        ],
        Method(
            "linf9",
            "linf9",
            "min",
            "kcal/mol",
            "https://github.com/cyangNYU/Lin_F9_test",
        ),
        Method(
            "rfscorevs",
            "rfscorevs",
            "max",
            "predicted pK",
            "https://github.com/oddt/rfscorevs_binary",
        ),
        Method(
            "korp_pl",
            "korp_pl",
            "min",
            "potential score",
            "https://github.com/chaconlab/KORP-PL",
        ),
        Method(
            "convex_pl",
            "convex_pl",
            "max",
            "potential score",
            "https://team.inria.fr/nano-d/software/convex-pl/",
        ),
        Method(
            "convex_plr",
            "convex_pl",
            "max",
            "regression score",
            "https://team.inria.fr/nano-d/software/convex-pl/",
        ),
    ]
}


def available_methods():
    """Return adapter metadata, not a claim that dependencies are installed.

    Model variants/CPU builds are not counted as additional tools. Several
    outputs are correlated or share an engine. AD4 here is the Smina/GNINA
    ad4_scoring implementation, not an AutoGrid-backed AutoDock4 calculation.
    """
    return [asdict(m) for m in _METHODS.values()]


def _number(text, label):
    try:
        value = float(text)
    except (TypeError, ValueError) as exc:
        raise RescoringError(f"Invalid {label}: {text}") from exc
    if not math.isfinite(value):
        raise RescoringError(f"Nonfinite {label}")
    return value


def _energy(log):
    values = re.findall(r"^\s*Affinity:\s*(\S+)", log, re.M)
    if len(values) != 1:
        raise RescoringError(f"Expected one Affinity record, got {len(values)}")
    return _number(values[0], "Affinity")


def _potential(log, backend="korp_pl"):
    label = "energy" if backend == "korp_pl" else "score"
    counts = re.findall(r"^\s*Number of decoys:\s*(\d+)\s*$", log, re.M)
    records = re.findall(r"^\s*model\b[^\n]*", log, re.M)
    match = (
        re.fullmatch(rf"\s*model\s+0\s*,\s*{label}\s*=\s*(\S+)\s*", records[0])
        if len(records) == 1
        else None
    )
    if counts != ["1"] or match is None:
        raise RescoringError("Expected one decoy and one model 0 potential record")
    return _number(match.group(1), label)


# These upstream builds return 1 on successful scoring. Other nonzero exits
# remain failures. Compatibility requires an exact binary hash, a single finite
# model record, and no diagnostics; the original exit is retained in provenance.
_POTENTIAL_EXIT1_BUILDS = {
    "korp_pl": "cd1776c362005eb697ff4956dc8c872ef5431dda2f8cf8d0c2df78375ec24d8b",
    "convex_pl": "7ed44947dc84cdfd61847b5286110f5bce120b2632ea8a4eb2192285d02a436d",
}


def _protein_pdb(path):
    """Reject empty/malformed protein inputs that upstream tools may score."""
    residues = {}
    for line in Path(path).read_text().splitlines():
        if not line.startswith("ATOM  "):
            continue
        try:
            xyz = [float(line[i : i + 8]) for i in (30, 38, 46)]
        except ValueError as exc:
            raise RescoringError("Malformed receptor PDB coordinates") from exc
        if not all(math.isfinite(v) for v in xyz):
            raise RescoringError("Nonfinite receptor PDB coordinates")
        residues.setdefault(line[21:27], set()).add(line[12:16].strip())
    if not any({"N", "CA", "C"} <= atoms for atoms in residues.values()):
        raise RescoringError(
            "Receptor PDB requires protein ATOM records with N/CA/C backbone"
        )


def _rfscore(path, pose_id):
    if not path.is_file():
        raise RescoringError("RF-Score-VS did not create a score file")
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1 or rows[0].get("name") != pose_id:
        raise RescoringError("RF-Score-VS output pose identity/count mismatch")
    # The published standalone binary implements v2; refuse ambiguous outputs.
    if "RFScoreVS_v2" not in rows[0]:
        raise RescoringError("RF-Score-VS output lacks RFScoreVS_v2")
    return _number(rows[0]["RFScoreVS_v2"], "RFScoreVS_v2")


def _validate_poses(poses):
    frame = poses.copy(deep=True).reset_index(drop=True)
    required = ["pose_id", "receptor_id", "ligand_id", "engine", "mol"]
    if frame.empty or any(k not in frame for k in required):
        raise ValueError(f"Nonempty input requires {required}")
    for key in required[:-1]:
        if not frame[key].map(lambda v: isinstance(v, str) and bool(v.strip())).all():
            raise ValueError(f"{key} requires nonempty strings")
    if frame.pose_id.duplicated().any():
        raise ValueError("Duplicate pose_id")
    if frame.pose_id.str.contains(r"[\r\n\x00]").any():
        raise ValueError("pose_id cannot contain newline or NUL characters")
    for mol in frame.mol:
        if mol is None or not mol.GetNumHeavyAtoms() or mol.GetNumConformers() != 1:
            raise ValueError("Each pose requires heavy atoms and exactly one conformer")
        if (
            not mol.GetConformer().Is3D()
            or not np.isfinite(mol.GetConformer().GetPositions()).all()
        ):
            raise ValueError("Coordinates must be finite and marked 3D")
    return frame


def _group_columns(pool_engines):
    return ["receptor_id", "ligand_id"] + ([] if pool_engines else ["engine"])


def _rank(scores, pool_engines):
    frame = scores.copy()
    groups = _group_columns(pool_engines) + ["method"]
    frame["rank"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    # In a partially failed group, no rank is issued for any pose. This avoids
    # presenting a survivor-only best pose as though the full pool was scored.
    for _, group in frame.groupby(groups, sort=False):
        if not group.status.eq("ok").all():
            continue
        direction = group.direction.iloc[0]
        ordered = group.sort_values(
            ["score", "pose_id"], ascending=[direction == "min", True]
        )
        frame.loc[ordered.index, "rank"] = range(1, len(ordered) + 1)
    return frame


def rank_consensus(scores, *, methods, pool_engines=False, weights=None):
    """Mean normalized within-group ranks for an explicitly chosen method set.

    Lower consensus is better. Ties share average ranks before normalization;
    pose_id only breaks final ties. Missing/error scores make the entire group
    ineligible. Rank-1 fields are not reused because their tie-breaking is ordinal.
    This is an aggregation option, not an independently validated scoring model.
    """
    methods = list(methods)
    if len(methods) < 2 or len(set(methods)) != len(methods):
        raise ValueError("Consensus requires at least two distinct method names")
    if weights is not None and set(weights) != set(methods):
        raise ValueError("Weights must cover exactly the chosen methods")
    weights = {m: _number((weights or {}).get(m, 1), "weight") for m in methods}
    if any(v <= 0 for v in weights.values()):
        raise ValueError("Consensus weights must be positive")
    if not set(methods) <= set(scores.method):
        raise ValueError("Requested consensus methods are missing")
    groups = _group_columns(pool_engines)
    output = []
    for _, group in scores.groupby(groups, sort=False):
        selected = group[group.method.isin(methods)]
        ids = sorted(group.pose_id.unique())
        if selected.duplicated(["pose_id", "method"]).any():
            raise ValueError("Duplicate pose/method score")
        if (
            len(selected) != len(ids) * len(methods)
            or not selected.status.eq("ok").all()
        ):
            raise RescoringError("Consensus refuses incomplete or failed method groups")
        totals = pd.Series(0.0, index=ids)
        for method in methods:
            values = (
                selected[selected.method == method].set_index("pose_id").reindex(ids)
            )
            if values.direction.nunique() != 1 or values.direction.iloc[0] not in {
                "min",
                "max",
            }:
                raise ValueError("Invalid score direction")
            numeric = pd.to_numeric(values.score, errors="raise")
            if not np.isfinite(numeric).all():
                raise RescoringError("Nonfinite consensus input")
            ranks = numeric.rank(
                method="average", ascending=values.direction.iloc[0] == "min"
            )
            normalized = (ranks - 1) / max(len(ids) - 1, 1)
            totals += weights[method] * normalized
        totals /= sum(weights.values())
        ordered = sorted(ids, key=lambda pid: (totals[pid], pid))
        for rank, pid in enumerate(ordered, 1):
            row = group[group.pose_id == pid].iloc[0]
            output.append(
                {
                    **{g: row[g] for g in groups},
                    "pose_id": pid,
                    "consensus_score": float(totals[pid]),
                    "consensus_rank": rank,
                }
            )
    result = pd.DataFrame(output)
    result.attrs["consensus"] = dict(
        methods=methods, weights=weights, pool_engines=pool_engines
    )
    return result


@dataclass
class RescoringResult:
    poses: pd.DataFrame
    scores: pd.DataFrame
    provenance: dict

    def top_poses(self, method, n=1):
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer")
        if method not in set(self.scores.method):
            raise ValueError(f"Method not present: {method}")
        selected = self.scores[
            (self.scores.method == method) & (self.scores["rank"] <= n)
        ]
        return selected.merge(
            self.poses, on="pose_id", suffixes=("_rescore", ""), validate="one_to_one"
        )

    def consensus(self, methods, *, weights=None):
        return rank_consensus(
            self.scores,
            methods=methods,
            weights=weights,
            pool_engines=self.provenance["pool_engines"],
        )

    def export(self, output_dir, *, consensus=None):
        """Atomically write original-order poses, scores, provenance, and inputs."""
        dest = Path(output_dir).resolve()
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as temporary:
            staged = Path(temporary) / "results"
            staged.mkdir()
            self.scores.to_csv(staged / "scores.csv", index=False)
            self.poses.drop(columns="mol").to_csv(
                staged / "pose_metadata.csv", index=False
            )
            if consensus is not None:
                consensus.to_csv(staged / "consensus.csv", index=False)
            export_provenance = dict(self.provenance)
            if consensus is not None:
                export_provenance["consensus"] = consensus.attrs.get("consensus", {})
            (staged / "provenance.json").write_text(
                json.dumps(export_provenance, indent=2, allow_nan=False) + "\n"
            )
            with Chem.SDWriter(str(staged / "poses.sdf")) as writer:
                for row in self.poses.to_dict("records"):
                    mol = Chem.Mol(row["mol"])
                    mol.SetProp("prodock_pose_id", row["pose_id"])
                    writer.write(mol)
            staged.rename(dest)


class RescoringPipeline:
    """Run selected fixed-pose methods with explicit dependency paths.

    ``executables`` keys: gnina, smina, linf9, rfscorevs, korp_pl, convex_pl,
    obabel. Empirical methods use smina if supplied, otherwise gnina if supplied,
    otherwise bundled Smina. GNINA options are limited to cnn, cpu, seed, gpu.
    No extra shell arguments, implicit model downloads, or coordinate refinement.
    ``on_error='raise'`` is atomic; 'record' retains explicit failed score rows
    and withholds rankings for any incomplete method/group.
    """

    def __init__(
        self,
        methods,
        *,
        executables=None,
        cnn=None,
        cpu=1,
        seed=42,
        gpu=False,
        gpu_device=None,
        timeout=300,
        on_error="raise",
        gnina_batch_size=1,
        reuse_cache_dir=None,
    ):
        if isinstance(methods, str):
            raise ValueError("methods must be a sequence of names, not a string")
        if isinstance(gnina_batch_size, bool) or not isinstance(gnina_batch_size, int) or gnina_batch_size < 1:
            raise ValueError("gnina_batch_size must be a positive integer")
        self.gnina_batch_size = gnina_batch_size
        self.reuse_cache_dir = reuse_cache_dir
        self.methods = list(methods)
        if not self.methods or len(set(self.methods)) != len(self.methods):
            raise ValueError("Choose one or more distinct methods")
        unknown = set(self.methods) - _METHODS.keys()
        if unknown:
            raise ValueError(f"Unknown methods: {sorted(unknown)}")
        if on_error not in {"raise", "record"}:
            raise ValueError("on_error must be raise or record")
        if isinstance(cpu, bool) or not isinstance(cpu, int) or cpu < 1:
            raise ValueError("cpu must be a positive integer")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**31:
            raise ValueError("Invalid seed")
        if cnn is not None and (
            not isinstance(cnn, str) or not cnn or cnn.startswith("-")
        ):
            raise ValueError("cnn must be a built-in model/ensemble name")
        self.gpu_device = _gpu_options(gpu, gpu_device)
        if gpu and not any(_METHODS[m].backend == "gnina" for m in self.methods):
            raise ValueError("gpu=True requires a GNINA CNN scoring method")
        try:
            self.timeout = float(timeout)
        except (TypeError, ValueError) as exc:
            raise ValueError("timeout must be a positive finite number") from exc
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout must be positive")
        self.executables = dict(executables or {})
        if set(self.executables) - {
            "gnina",
            "smina",
            "linf9",
            "rfscorevs",
            "korp_pl",
            "convex_pl",
            "obabel",
        }:
            raise ValueError("Unknown executable key")
        self.cnn, self.cpu, self.seed, self.gpu, self.on_error = (
            cnn,
            cpu,
            seed,
            bool(gpu),
            on_error,
        )

    def check_dependencies(self):
        """Check executable availability without launching molecular calculations."""
        keys = {self._backend(m) for m in self.methods}
        if keys & {"korp_pl", "convex_pl"}:
            keys.add("obabel")
        status = {}
        for key in sorted(keys):
            try:
                status[key] = dict(available=True, path=self._resolve(key))
            except FileNotFoundError as exc:
                status[key] = dict(available=False, error=str(exc))
        return status

    def _backend(self, method):
        backend = _METHODS[method].backend
        if backend == "empirical":
            backend = (
                "smina"
                if "smina" in self.executables
                else "gnina" if "gnina" in self.executables else "smina"
            )
        return backend

    def _resolve(self, key):
        default = {
            "rfscorevs": "rf-score-vs",
            "korp_pl": "KORP-PL",
            "convex_pl": "Convex-PL",
            "linf9": "LinF9",
        }.get(key, key)
        candidate = self.executables.get(key, default)
        found = shutil.which(str(candidate))
        if not found and key == "smina" and key not in self.executables:
            candidate = Path(__file__).resolve().parents[2] / "dock/binary/smina"
            found = shutil.which(str(candidate))
        if not found:
            raise FileNotFoundError(f"Missing executable {key}: {candidate}")
        return str(Path(found).resolve())

    def _run(self, command, work, *, potential_backend=None):
        start = time.perf_counter()
        try:
            proc = subprocess.run(
                command,
                cwd=work,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RescoringError(f"Command failed: {exc}") from exc
        evidence = dict(
            command=command,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            seconds=time.perf_counter() - start,
        )
        compatible_exit = False
        if (
            proc.returncode == 1
            and potential_backend in _POTENTIAL_EXIT1_BUILDS
            and _sha256(command[0]) == _POTENTIAL_EXIT1_BUILDS[potential_backend]
            and not proc.stderr.strip()
        ):
            try:
                _potential(proc.stdout, potential_backend)
                compatible_exit = all(
                    not line.strip()
                    or line.startswith("#")
                    or re.fullmatch(r"Number of decoys:\s*1\s*", line)
                    or re.fullmatch(
                        r"model\s+0\s*,\s*(?:energy|score)\s*=\s*\S+\s*", line
                    )
                    for line in proc.stdout.splitlines()
                )
            except RescoringError:
                pass
        if compatible_exit:
            evidence["exit_compatibility"] = "verified_sha256_single_potential_record"
        if proc.returncode and not compatible_exit:
            error = RescoringError(
                f"Exit {proc.returncode}: {proc.stderr[-1500:]} {proc.stdout[-1500:]}"
            )
            error.evidence = evidence
            raise error
        return proc.stdout, evidence

    def _mol2(self, mol, sdf, target, executable, work):
        _, log = self._run(
            [executable, "-isdf", str(sdf), "-omol2", "-O", str(target)], work
        )
        converted = Chem.MolFromMol2File(str(target), sanitize=False, removeHs=False)
        if converted is None:
            raise RescoringError("Cannot validate converted MOL2")

        def heavy(m):
            ids = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() > 1]
            numbers = [m.GetAtomWithIdx(i).GetAtomicNum() for i in ids]
            remap = {j: i for i, j in enumerate(ids)}
            edges = {
                tuple(sorted((remap[b.GetBeginAtomIdx()], remap[b.GetEndAtomIdx()])))
                for b in m.GetBonds()
                if b.GetBeginAtomIdx() in remap and b.GetEndAtomIdx() in remap
            }
            return numbers, edges, m.GetConformer().GetPositions()[ids]

        a, b = heavy(mol), heavy(converted)
        if a[:2] != b[:2] or not np.allclose(a[2], b[2], atol=0.00011, rtol=0):
            raise RescoringError(
                "MOL2 conversion changed heavy-atom identity, connectivity or coordinates"
            )
        return log

    def rescore(self, poses, receptors, *, pool_engines=False):
        """Score a DataFrame. receptors[id] is a path or {'pdb':..., 'pdbqt':...}.

        KORP/Convex need prepared PDB; GNINA/Smina/LinF9 accept PDB/PDBQT.
        Original molecules and score columns are returned unmodified. The score
        table is long-form (pose_id, method, score, rank, status, error).
        """
        frame = _validate_poses(poses)
        keys = {self._backend(m) for m in self.methods}
        if keys & {"korp_pl", "convex_pl"}:
            keys.add("obabel")
        paths, missing = {}, {}
        for key in sorted(keys):
            try:
                paths[key] = self._resolve(key)
            except FileNotFoundError as exc:
                if self.on_error == "raise":
                    raise
                missing[key] = str(exc)
        raw = {}
        for rid in frame.receptor_id.unique():
            spec = receptors[rid]
            if isinstance(spec, (str, Path)):
                spec = {Path(spec).suffix.lower().lstrip("."): spec}
            if not spec or set(spec) - {"pdb", "pdbqt"}:
                raise ValueError("Receptor format keys must be pdb/pdbqt")
            raw[rid] = {fmt: Path(p).resolve() for fmt, p in spec.items()}
            for fmt, p in raw[rid].items():
                if not p.is_file() or p.suffix.lower() != "." + fmt:
                    raise ValueError(f"Invalid receptor: {p}")
        from prodock.postprocess._execution_identity import ExecutableIdentity
        gnina_identity = ExecutableIdentity(paths["gnina"]) if "gnina" in paths else None
        provenance = dict(
            run_id=uuid.uuid4().hex,
            created_at=datetime.now(timezone.utc).isoformat(),
            methods=[asdict(_METHODS[m]) for m in self.methods],
            pool_engines=pool_engines,
            options=dict(
                cnn=self.cnn or "executable_default",
                cpu=self.cpu,
                seed=self.seed,
                gpu=self.gpu,
                gpu_device=self.gpu_device,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                timeout=self.timeout,
                on_error=self.on_error,
                gnina_batch_size=self.gnina_batch_size,
                reuse_cache_dir=str(self.reuse_cache_dir) if self.reuse_cache_dir else None,
            ),
            executables={k: dict(path=p, sha256=gnina_identity.sha256 if k == "gnina" else _sha256(p))
                         for k, p in paths.items()},
            missing_dependencies=missing,
            receptors={},
            poses={},
            calls=[],
        )
        provenance["adapter_source_sha256"] = _sha256(__file__)
        try:
            provenance["prodock_version"] = version("prodock")
        except PackageNotFoundError:
            provenance["prodock_version"] = "uninstalled_source"
        records = []
        with tempfile.TemporaryDirectory(prefix="prodock-rescore-") as temp:
            work = Path(temp)
            snapshots = {}
            for i, (rid, formats) in enumerate(raw.items()):
                snapshots[rid], provenance["receptors"][rid] = {}, {}
                for fmt, path in formats.items():
                    digest = _sha256(path)
                    target = work / f"receptor-{i}.{fmt}"
                    shutil.copyfile(path, target)
                    if _sha256(target) != digest:
                        raise RescoringError("Receptor changed during snapshot")
                    snapshots[rid][fmt] = target
                    provenance["receptors"][rid][fmt] = dict(
                        path=str(path), sha256=digest
                    )
            batched_scores, batch_error = None, None
            if (self.gnina_batch_size > 1 or self.reuse_cache_dir) and any(_METHODS[m].backend == "gnina" for m in self.methods) and "gnina" not in missing:
                from prodock.postprocess.gnina_rescore import GninaRescorer
                from prodock.postprocess.gnina_batch import score_rows
                scorer = GninaRescorer(paths["gnina"], cnn=self.cnn, cpu=self.cpu,
                                      seed=self.seed, gpu=self.gpu, gpu_device=self.gpu_device,
                                      timeout=self.timeout, batch_size=self.gnina_batch_size,
                                      reuse_cache_dir=self.reuse_cache_dir)
                try:
                    batched_scores, batch_details, batch_calls = score_rows(
                        scorer, frame.to_dict("records"),
                        {rid: formats.get("pdbqt", formats.get("pdb")) for rid, formats in snapshots.items()},
                        _executable_identity=gnina_identity,
                    )
                    provenance["gnina_batches"] = batch_calls
                    provenance["gnina_pose_provenance"] = batch_details
                except RescoringError as exc:
                    if self.on_error == "raise":
                        raise
                    # A malformed batch is not partially accepted or positionally matched.
                    batch_error = str(exc)
            for pose_index, row in enumerate(frame.to_dict("records")):
                mol = Chem.Mol(row["mol"])
                mol.SetProp("_Name", row["pose_id"])
                sdf, mol2 = (
                    work / f"pose-{pose_index}.sdf",
                    work / f"pose-{pose_index}.mol2",
                )
                with Chem.SDWriter(str(sdf)) as writer:
                    writer.write(mol)
                provenance["poses"][row["pose_id"]] = dict(
                    input_sdf_sha256=_sha256(sdf)
                )
                cnn_cache = batched_scores.get(row["pose_id"]) if batched_scores is not None else None
                cnn_error, mol2_ready = batch_error, False
                for method in self.methods:
                    metadata = _METHODS[method]
                    backend = self._backend(method)
                    record = dict(
                        pose_id=row["pose_id"],
                        receptor_id=row["receptor_id"],
                        ligand_id=row["ligand_id"],
                        engine=row["engine"],
                        method=method,
                        direction=metadata.direction,
                        units=metadata.units,
                        score=None,
                        status="failed",
                        error=None,
                    )
                    try:
                        if backend in missing:
                            raise RescoringError(missing[backend])
                        formats = snapshots[row["receptor_id"]]
                        if backend in {"korp_pl", "convex_pl"}:
                            if "pdb" not in formats:
                                raise RescoringError(
                                    f"{method} requires prepared receptor PDB"
                                )
                            if "obabel" in missing:
                                raise RescoringError(missing["obabel"])
                            receptor = formats["pdb"]
                            _protein_pdb(receptor)
                            if not mol2_ready:
                                log = self._mol2(mol, sdf, mol2, paths["obabel"], work)
                                provenance["calls"].append(
                                    dict(
                                        pose_id=row["pose_id"],
                                        method="mol2_conversion",
                                        **log,
                                    )
                                )
                                mol2_ready = True
                        else:
                            receptor = formats.get("pdbqt", formats.get("pdb"))
                        exe = paths[backend]
                        if metadata.backend == "gnina":
                            if cnn_error:
                                raise RescoringError(cnn_error)
                            if cnn_cache is None:
                                cmd = [
                                    exe,
                                    "--receptor",
                                    str(receptor),
                                    "--ligand",
                                    str(sdf),
                                    "--score_only",
                                    "--cnn_scoring",
                                    "rescore",
                                    "--cpu",
                                    str(self.cpu),
                                    "--seed",
                                    str(self.seed),
                                ]
                                if not self.gpu:
                                    cmd.append("--no_gpu")
                                else:
                                    cmd += ["--device", str(self.gpu_device)]
                                if self.cnn:
                                    cmd += ["--cnn", self.cnn]
                                try:
                                    stdout, log = self._run(cmd, work)
                                    provenance["calls"].append(
                                        dict(
                                            pose_id=row["pose_id"],
                                            method="gnina",
                                            **log,
                                        )
                                    )
                                    if self.gpu:
                                        _check_gpu_execution(stdout, log["stderr"])
                                    cnn_cache = _parse_scores(stdout)
                                except RescoringError as exc:
                                    cnn_error = str(exc)
                                    raise
                            value = cnn_cache[method]
                        elif metadata.backend in {"empirical", "linf9"}:
                            sf = "Lin_F9" if method == "linf9" else method
                            cmd = [
                                exe,
                                "--receptor",
                                str(receptor),
                                "--ligand",
                                str(sdf),
                                "--score_only",
                                "--scoring",
                                sf,
                                "--cpu",
                                str(self.cpu),
                                "--seed",
                                str(self.seed),
                            ]
                            if backend == "gnina":
                                cmd += ["--cnn_scoring", "none", "--no_gpu"]
                            stdout, log = self._run(cmd, work)
                            provenance["calls"].append(
                                dict(pose_id=row["pose_id"], method=method, **log)
                            )
                            value = _energy(stdout)
                        elif backend in {"korp_pl", "convex_pl"}:
                            cmd = [
                                exe,
                                "--receptor",
                                str(receptor),
                                "--ligand",
                                str(mol2),
                                "--mol2",
                            ]
                            if method == "convex_plr":
                                cmd.append("--regscore")
                            stdout, log = self._run(
                                cmd, work, potential_backend=backend
                            )
                            provenance["calls"].append(
                                dict(pose_id=row["pose_id"], method=method, **log)
                            )
                            value = _potential(stdout, backend)
                        elif backend == "rfscorevs":
                            output = work / f"rf-{pose_index}.csv"
                            cmd = [
                                exe,
                                "--receptor",
                                str(receptor),
                                str(sdf),
                                "-O",
                                str(output),
                                "-n",
                                str(self.cpu),
                            ]
                            _, log = self._run(cmd, work)
                            provenance["calls"].append(
                                dict(pose_id=row["pose_id"], method=method, **log)
                            )
                            value = _rfscore(output, row["pose_id"])
                        else:
                            raise RescoringError(f"Unsupported backend {backend}")
                        record.update(status="ok", score=_number(value, method))
                    except (RescoringError, OSError, ValueError) as exc:
                        if hasattr(exc, "evidence"):
                            provenance["calls"].append(
                                dict(
                                    pose_id=row["pose_id"],
                                    method=method,
                                    **exc.evidence,
                                )
                            )
                        if self.on_error == "raise":
                            raise RescoringError(
                                f"{row['pose_id']} / {method}: {exc}"
                            ) from exc
                        record["error"] = str(exc)
                    records.append(record)
        for key, path in paths.items():
            if key == "gnina":
                gnina_identity.finish()
                continue
            if _sha256(path) != provenance["executables"][key]["sha256"]:
                raise RescoringError(f"Executable changed during scoring: {key}")
        result = RescoringResult(
            frame, _rank(pd.DataFrame(records), pool_engines), provenance
        )
        return result

    def rescore_database(self, database, receptors, *, pool_engines=False, **filters):
        """Append a complete run, including explicit failures in record mode.

        Original poses/scores are untouched. Nested savepoints preserve the
        caller's transaction; altered source rows cause rollback of this write.
        """
        if {"as_dataframe", "include_mol", "include_interactions"} & filters.keys():
            raise ValueError("Result-shaping filters are not supported")

        def snapshot():
            return {
                p.pose_db_id: tuple(
                    tuple(r)
                    for r in database.connection.execute(
                        "SELECT p.*,s.* FROM poses p LEFT JOIN pose_scores s ON p.pose_db_id=s.pose_db_id WHERE p.pose_db_id=?",
                        (p.pose_db_id,),
                    )
                )
                for p in poses
            }

        with database._transaction():
            poses = database.query_poses(**filters)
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
                for p in poses
            ]
        )
        result = self.rescore(frame, receptors, pool_engines=pool_engines)
        result.provenance["database_source_sha256"] = {
            str(k): hashlib.sha256(repr(v).encode()).hexdigest()
            for k, v in before.items()
        }
        ids = dict(zip(frame.pose_id, frame.pose_db_id))
        run_id = result.provenance["run_id"]
        with database._transaction():
            if snapshot() != before:
                raise RescoringError("Original database rows changed during scoring")
            conn = database.connection
            conn.execute(
                "CREATE TABLE IF NOT EXISTS rescore_runs (run_id TEXT PRIMARY KEY, provenance_json TEXT NOT NULL)"
            )
            conn.execute("""CREATE TABLE IF NOT EXISTS rescore_results (
                run_id TEXT NOT NULL REFERENCES rescore_runs(run_id) ON DELETE CASCADE,
                pose_db_id INTEGER NOT NULL REFERENCES poses(pose_db_id) ON DELETE CASCADE,
                method TEXT NOT NULL, score REAL, rank INTEGER, direction TEXT NOT NULL,
                units TEXT NOT NULL, status TEXT NOT NULL, error TEXT,
                PRIMARY KEY(run_id,pose_db_id,method))""")
            conn.execute(
                "INSERT INTO rescore_runs VALUES (?,?)",
                (run_id, json.dumps(result.provenance, allow_nan=False)),
            )
            conn.executemany(
                "INSERT INTO rescore_results VALUES (?,?,?,?,?,?,?,?,?)",
                [
                    (
                        run_id,
                        int(ids[r.pose_id]),
                        r.method,
                        None if pd.isna(r.score) else float(r.score),
                        None if pd.isna(r.rank) else int(r.rank),
                        r.direction,
                        r.units,
                        r.status,
                        r.error,
                    )
                    for r in result.scores.itertuples(index=False)
                ],
            )
        return result
