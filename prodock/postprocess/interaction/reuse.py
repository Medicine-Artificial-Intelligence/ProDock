"""Per-pose interaction reuse with explicit successful-empty entries."""

from pathlib import Path
import hashlib
import tempfile

import pandas as pd
from rdkit import Chem

from prodock.reuse import ArtifactCache, atomic_copy, content_key, file_hash, source_identity, versions
from .models import PoseInteractionTableResult
from .flatten import POSE_EVENT_COLUMNS, POSE_SUMMARY_COLUMNS


def cached_interactions(runner, *, poses, receptor_pdb_by_id, cache_dir, **options):
    # Vector objects have a separate alignment contract; keep that route ordered
    # and uncached until an exact portable encoding is provided.
    if (
        not options.get("include_interaction_events", True)
        or options.get("include_bitvectors")
        or options.get("include_countvectors")
    ):
        return runner(poses=poses, receptor_pdb_by_id=receptor_pdb_by_id, **options)
    # Preserve the ordered compatibility route for nonstandard caller indices
    # or custom identity columns rather than silently changing their semantics.
    if (
        poses.index.name is not None
        or not poses.index.equals(pd.RangeIndex(len(poses)))
        or any(
            options.get(k) is not None
            for k in ("pose_id_col", "receptor_col", "ligand_col", "engine_col", "pose_rank_col", "mol_col")
        )
    ):
        return runner(poses=poses, receptor_pdb_by_id=receptor_pdb_by_id, **options)
    frame = poses.copy()
    frame["mol"] = [Chem.Mol(m) if m is not None else None for m in frame.mol]
    frame["pose_id"] = (
        frame["receptor_id"].astype(str)
        + "__"
        + frame["ligand_id"].astype(str)
        + "__"
        + frame["engine"].astype(str)
        + "__pose"
        + frame["pose_rank"].astype(str)
    )
    if frame.pose_id.duplicated().any():
        raise ValueError("Interaction reuse requires unique pose identities")
    cache = ArtifactCache(Path(cache_dir) / "interactions")
    identity = {
        "stage": "interaction-v1",
        "options": options,
        "ignored_location_properties": ["source_file"],
        "versions": versions("prolif", "rdkit", "MDAnalysis"),
        "source": source_identity(Path(__file__).parent),
    }
    summaries, events, errors, keys, hits = {}, {}, [], {}, []
    settings = {}
    with tempfile.TemporaryDirectory(prefix="prodock-profile-") as temporary:
        snapshots, hashes = {}, {}
        for i, (rid, source) in enumerate(receptor_pdb_by_id.items()):
            digest = file_hash(source)
            path = Path(temporary) / f"receptor-{i}.pdb"
            atomic_copy(source, path)
            if file_hash(path) != digest:
                raise RuntimeError("Receptor changed while snapshotting")
            snapshots[str(rid)], hashes[str(rid)] = str(path), digest
        missing = []
        for index, row in enumerate(frame.itertuples(index=False)):
            if row.mol is None:
                # Leave invalid molecules to the normal failure policy.
                missing.append(index)
                continue
            identity_mol = Chem.Mol(row.mol)
            # PoseCrawler records each run's output location as provenance. It
            # does not affect ProLIF chemistry; retain it on returned molecules.
            if identity_mol.HasProp("source_file"):
                identity_mol.ClearProp("source_file")
            blob = identity_mol.ToBinary(
                Chem.PropertyPickleOptions.AllProps | Chem.PropertyPickleOptions.CoordsAsDouble
            )
            key = content_key(
                {
                    **identity,
                    "pose_id": str(row.pose_id),
                    "receptor": hashes[str(row.receptor_id)],
                    "molecule": hashlib.sha256(blob).hexdigest(),
                }
            )
            keys[str(row.pose_id)] = key
            cached = cache.get(key)
            if cached is None:
                missing.append(index)
            else:
                payload, _ = cached
                summaries[row.pose_id], events[row.pose_id] = payload["summary"], payload["events"]
                settings = payload["settings"]
                hits.append(row.pose_id)
        if missing:
            selected = frame.iloc[missing].copy()
            selected["mol"] = [Chem.Mol(m) if m is not None else None for m in selected.mol]
            fresh = runner(poses=selected, receptor_pdb_by_id=snapshots, **options)
            settings = fresh.settings
            errors = fresh.errors
            failed = {str(pid) for error in errors for pid in error.get("batch_pose_ids", [])}
            summaries.update({str(row["pose_id"]): row for row in fresh.summary_df.to_dict("records")})
            events.update({str(row["pose_id"]): row for row in fresh.interaction_df.to_dict("records")})
            for pid in selected.pose_id:
                if pid in failed or pid not in keys or pid not in summaries or pid not in events:
                    continue
                # Null event payload with no failure is an explicit successful empty.
                payload = {"summary": summaries[pid], "events": events[pid], "settings": settings}
                with cache.lock(keys[pid]):
                    cache.put(keys[pid], payload)
        result = PoseInteractionTableResult(
            merged_df=frame,
            interaction_df=pd.DataFrame(
                [events[pid] for pid in frame.pose_id if pid in events], columns=POSE_EVENT_COLUMNS
            ),
            summary_df=pd.DataFrame(
                [summaries[pid] for pid in frame.pose_id if pid in summaries], columns=POSE_SUMMARY_COLUMNS
            ),
            receptor_pdb_by_id={str(k): Path(v) for k, v in receptor_pdb_by_id.items()},
            batch_size=options.get("batch_size", 1),
            settings=settings,
            errors=errors,
            molecule_names=frame.pose_id.tolist(),
        )
        result.settings = {
            **result.settings,
            "reuse": {"hits": len(hits), "computed": len(missing), "keys": keys, "cache_dir": str(cache.root)},
        }
        return result
