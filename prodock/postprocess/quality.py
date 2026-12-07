"""Retained full PoseBusters reports, with rule selection independent of inference.

Optional dependency: ``pip install prodock[quality]``. Failed checks are retained;
missing checks are unknown and cannot pass a selection rule. Poses are never
minimized, repaired or removed by this adapter.
"""

from dataclasses import dataclass
from pathlib import Path
import copy
import hashlib
import json
import math
import tempfile

import pandas as pd
from rdkit import Chem

from prodock.reuse import ArtifactCache, atomic_copy, content_key, file_hash, versions


def _portable(value):
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, dict):
        return {str(k): _portable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_portable(v) for v in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    raise TypeError(f"Unsupported quality diagnostic type: {type(value).__name__}")


@dataclass
class QualityReport:
    records: list
    provenance: dict

    def select(self, required_checks):
        """Return IDs passing every named boolean check, without recalculation."""
        checks = list(required_checks)
        if not checks or any(not isinstance(c, str) for c in checks):
            raise ValueError("Specify at least one named boolean quality check")
        return [
            r["pose_id"]
            for r in self.records
            if r["status"] == "checked" and all(r["diagnostics"].get(c) is True for c in checks)
        ]

    def to_dataframe(self):
        return pd.DataFrame(self.records)

    def export(self, path):
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
            source = Path(temporary) / "report.json"
            source.write_text(
                json.dumps({"provenance": self.provenance, "records": self.records}, indent=2, allow_nan=False)
                + "\n"
            )
            atomic_copy(source, destination)
        return destination


def check_pose_quality(poses, receptors, *, config="dock", reuse_cache_dir=None, on_error="raise"):
    """Check each uniquely identified pose, retaining all numeric/boolean outputs.

    Receptors maps receptor_id to PDB paths. ``config='mol'`` permits no receptor.
    Other built-in configurations requiring crystal reference ligands are not
    accepted. A configuration dictionary is captured verbatim in provenance.
    Cached diagnostic reports remain separate from any user exclusion policy.
    """
    from posebusters import PoseBusters

    if on_error not in {"raise", "record"}:
        raise ValueError("on_error must be raise or record")
    if not isinstance(config, dict) and config not in {"dock", "mol"}:
        raise ValueError("Use dock, mol, or an explicit configuration dictionary")
    if not {"pose_id", "receptor_id", "mol"}.issubset(poses.columns):
        raise ValueError("Quality checks require pose_id, receptor_id and mol")
    ids = poses.pose_id.tolist()
    if any(not isinstance(pid, str) or not pid for pid in ids) or len(set(ids)) != len(ids):
        raise ValueError("Quality checks require unique nonempty string pose IDs")
    buster = PoseBusters(config=copy.deepcopy(config))
    # Force a single calculation per pose in this ordered adapter.
    resolved = copy.deepcopy(buster.config)
    resolved.update(top_n=None, max_workers=0)
    buster.config = resolved
    recipe = {
        "stage": "quality-v1",
        "config": resolved,
        "ignored_location_properties": ["source_file"],
        "versions": versions("posebusters", "rdkit", "numpy"),
        "adapter": file_hash(__file__),
    }
    cache = ArtifactCache(Path(reuse_cache_dir) / "quality") if reuse_cache_dir else None
    records = []
    with tempfile.TemporaryDirectory(prefix="prodock-quality-") as temporary:
        snapshots = {}
        for row in poses.to_dict("records"):
            try:
                original = row["mol"]
                if original is None or original.GetNumConformers() != 1:
                    raise ValueError("Quality checks require one conformer per pose")
                mol = Chem.Mol(original)
                identity_mol = Chem.Mol(mol)
                if identity_mol.HasProp("source_file"):
                    identity_mol.ClearProp("source_file")
                mol_hash = hashlib.sha256(
                    identity_mol.ToBinary(
                        Chem.PropertyPickleOptions.AllProps | Chem.PropertyPickleOptions.CoordsAsDouble
                    )
                ).hexdigest()
                rid = row["receptor_id"]
                if rid not in snapshots:
                    source = receptors.get(rid)
                    if source is None and config != "mol":
                        raise ValueError(f"Missing receptor for {rid}")
                    if source is None:
                        snapshots[rid] = (None, None)
                    else:
                        digest = file_hash(source)
                        snapshot = Path(temporary) / (str(len(snapshots)) + Path(source).suffix)
                        atomic_copy(source, snapshot)
                        if file_hash(snapshot) != digest:
                            raise RuntimeError("Receptor changed while snapshotting")
                        snapshots[rid] = (snapshot, digest)
                receptor, receptor_hash = snapshots[rid]
                key = content_key({**recipe, "molecule": mol_hash, "receptor": receptor_hash})
                cached = cache.get(key) if cache else None
                if cached:
                    diagnostics = cached[0]["diagnostics"]
                else:
                    table = buster.bust(mol_pred=mol, mol_cond=receptor, full_report=True)
                    if len(table) != 1 or table.columns.duplicated().any():
                        raise RuntimeError("Quality report has ambiguous pose correspondence")
                    diagnostics = _portable(table.iloc[0].to_dict())
                    if not diagnostics:
                        raise RuntimeError("Quality engine returned no diagnostics")
                    if cache:
                        with cache.lock(key):
                            cache.put(key, {"diagnostics": diagnostics})
                records.append(
                    {
                        "pose_id": row["pose_id"],
                        "receptor_id": rid,
                        "status": "checked",
                        "diagnostics": diagnostics,
                        "molecule_sha256": mol_hash,
                        "receptor_sha256": receptor_hash,
                        "reuse": {"hit": bool(cached), "key": key},
                    }
                )
            except Exception as exc:
                if on_error == "raise":
                    raise
                records.append(
                    {
                        "pose_id": row["pose_id"],
                        "receptor_id": row["receptor_id"],
                        "status": "error",
                        "diagnostics": {},
                        "error": str(exc),
                    }
                )
    return QualityReport(records, recipe)
