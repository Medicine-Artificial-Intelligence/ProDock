"""Bounded public-API storage builds with complete source/raw-event audits."""

from pathlib import Path
import json
import sqlite3
import time
import collections
import hashlib
import functools


import numpy as np
import pandas as pd
from rdkit import Chem
from prodock.database.pose_db import PoseDatabase
from prodock.database.serialization import deserialize_mol


def map_event(event, mapping):
    return {**event, "protein_residue": mapping[event["protein_residue"]]}


def canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_only(path):
    connection = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def file_sizes(path):
    rows = []
    for p in [Path(path), Path(str(path) + "-wal"), Path(str(path) + "-shm")]:
        if p.exists():
            s = p.stat()
            rows.append({
                "name": p.name,
                "logical_bytes": s.st_size,
                "allocated_bytes": getattr(s, "st_blocks", 0) * 512,
            })
    return {
        "files": rows,
        "logical_bytes": sum(r["logical_bytes"] for r in rows),
        "allocated_bytes": sum(r["allocated_bytes"] for r in rows),
    }


def event_counter(db, pose_ids):
    marks = ",".join("?" for _ in pose_ids)
    rows = db.execute(
        f"""SELECT p.pose_id,i.interaction_type,i.residue_id,i.ligand_residue,
 i.ligand_atom_indices_json,i.protein_atom_indices_json,
 i.ligand_parent_atom_indices_json,i.protein_parent_atom_indices_json,
 i.distance,i.angle,i.metadata_json FROM interactions i JOIN poses p ON p.pose_db_id=i.pose_db_id
 WHERE p.pose_id IN ({marks})""",
        pose_ids,
    )
    out = collections.Counter()
    for row in rows:
        metadata = json.loads(row[10])
        metadata.pop("source_format", None)
        out[canon(list(row[:4]) + [json.loads(x) for x in row[4:8]] + list(row[8:10]) + [metadata])] += 1
    return out


@functools.lru_cache(maxsize=8)
def raw_events(path):
    return json.loads(Path(path).read_text())


def source_namespace(source):
    rows = source.execute(
        "SELECT receptor_id,preparation_residue,author_residue FROM application_namespace_map"
    ).fetchall()
    maps = {}
    for cid, old, new in rows:
        assert old not in maps.setdefault(cid, {})
        maps[cid][old] = new
    assert set(maps) == {"6WA2", "7ZYM", "5UGA"} and all(
        len(set(m.values())) == len(m) for m in maps.values()
    )
    provenance = json.loads(
        source.execute(
            "SELECT value_json FROM application_namespace_provenance WHERE key='correction'"
        ).fetchone()[0]
    )
    assert provenance["mapping"] == maps and provenance["coordinates_and_geometry_unchanged"]
    return maps, provenance


def raw_counter(frames, namespace, archive_root):
    out = collections.Counter()
    for f in frames:
        meta = f["pose_metadata"]
        if meta["profile_state"] != "measured":
            continue
        relative = Path(meta["raw_profile_file"]).parts[-3:]
        events = raw_events(archive_root.joinpath("original-events", *relative))
        assert f["pose_id"] in events
        for original_event in events[f["pose_id"]] or []:
            e = map_event(original_event, namespace[f["receptor_id"]])
            out[
                canon([
                    f["pose_id"],
                    e["interaction"],
                    e["protein_residue"],
                    e.get("ligand_residue"),
                    e.get("ligand_atom_indices") or [],
                    e.get("protein_atom_indices") or [],
                    e.get("ligand_parent_indices") or [],
                    e.get("protein_parent_indices") or [],
                    e.get("distance"),
                    e.get("angle"),
                    e.get("metadata") or {},
                ])
            ] += 1
    return out


def frames_from_source(source, ids):
    marks = ",".join("?" for _ in ids)
    rows = source.execute(
        f"""SELECT p.*,s.affinity,s.score_json,s.metadata_json score_metadata,
 l.metadata_json ligand_metadata,r.metadata_json receptor_metadata,e.metadata_json engine_metadata
 FROM poses p JOIN pose_scores s ON s.pose_db_id=p.pose_db_id
 JOIN ligands l ON l.ligand_id=p.ligand_id JOIN receptors r ON r.receptor_id=p.receptor_id
 JOIN engines e ON e.engine=p.engine WHERE p.pose_id IN ({marks}) ORDER BY p.pose_id""",
        ids,
    ).fetchall()
    frames = []
    for row in rows:
        frames.append({
            "pose_id": row["pose_id"],
            "receptor_id": row["receptor_id"],
            "ligand_id": row["ligand_id"],
            "engine": row["engine"],
            "pose_rank": row["pose_rank"],
            "affinity": row["affinity"],
            "mol": deserialize_mol(row["mol_blob"], compressed=bool(row["mol_is_compressed"])),
            "pose_metadata": json.loads(row["metadata_json"]),
            "score_data": json.loads(row["score_json"]),
            "score_metadata": json.loads(row["score_metadata"]),
            "ligand_metadata": json.loads(row["ligand_metadata"]),
            "receptor_metadata": json.loads(row["receptor_metadata"]),
            "engine_metadata": json.loads(row["engine_metadata"]),
        })
    assert {f["pose_id"] for f in frames} == set(ids)
    return frames


def detailed_payload(source, ids):
    marks = ",".join("?" for _ in ids)
    output = {pid: {} for pid in ids}
    for row in source.execute(
        f"""SELECT p.pose_id,i.* FROM interactions i JOIN poses p ON p.pose_db_id=i.pose_db_id
 WHERE p.pose_id IN ({marks}) ORDER BY i.interaction_id""",
        ids,
    ):
        event = {
            "protein_residue": row["residue_id"],
            "ligand_residue": row["ligand_residue"],
            "distance": row["distance"],
            "angle": row["angle"],
            "indices": {
                "ligand": json.loads(row["ligand_atom_indices_json"]),
                "protein": json.loads(row["protein_atom_indices_json"]),
            },
            "parent_indices": {
                "ligand": json.loads(row["ligand_parent_atom_indices_json"]),
                "protein": json.loads(row["protein_parent_atom_indices_json"]),
            },
            "metadata": json.loads(row["metadata_json"]),
        }
        output[row["pose_id"]].setdefault(row["interaction_type"], {}).setdefault(
            row["residue_id"], []
        ).append(event)
    return output


def atom_bond_identity(mol):
    return {
        "atoms": [
            (
                a.GetAtomicNum(),
                a.GetIsotope(),
                a.GetFormalCharge(),
                str(a.GetChiralTag()),
                a.GetIsAromatic(),
                a.GetNumExplicitHs(),
                a.GetNumRadicalElectrons(),
                a.GetAtomMapNum(),
            )
            for a in mol.GetAtoms()
        ],
        "bonds": [
            (
                b.GetBeginAtomIdx(),
                b.GetEndAtomIdx(),
                str(b.GetBondType()),
                b.GetIsAromatic(),
                str(b.GetStereo()),
                list(b.GetStereoAtoms()),
                str(b.GetBondDir()),
            )
            for b in mol.GetBonds()
        ],
    }


def build_database(
    source_path, destination, compound_ids, *, full_events, run_config, batch_size=128, top10=False
):
    destination = Path(destination)
    assert not destination.exists()
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = read_only(source_path)
    source_hash = sha(source_path)
    marks = ",".join("?" for _ in compound_ids)
    if top10:
        source.execute("CREATE TEMP VIEW poses AS SELECT * FROM main.poses WHERE pose_rank BETWEEN 1 AND 10")
    ids = [
        r[0]
        for r in source.execute(
            f"SELECT pose_id FROM poses WHERE ligand_id IN ({marks}) ORDER BY pose_id", compound_ids
        )
    ]
    expected_runs = [dict(row) for row in source.execute("SELECT * FROM runs ORDER BY run_id")]
    namespace, namespace_provenance = source_namespace(source)
    config = {
        **run_config,
        "source_database_sha256": source_hash,
        "source_runs": expected_runs,
        "author_namespace_provenance": namespace_provenance,
        "storage_arm": "complete_events" if full_events else "pose_only_storage_ablation",
        "not_new_scientific_data": True,
    }
    metrics = {
        "source_read_seconds": 0.0,
        "public_insert_seconds": 0.0,
        "audit_seconds": 0.0,
        "valid_poses": len(ids),
        "events": 0,
        "batches": 0,
        "max_coordinate_error_from_source_db_A": 0.0,
        "maximum_observed_open_logical_bytes": 0,
        "maximum_observed_open_allocated_bytes": 0,
        "intended_compounds": len(compound_ids),
        "intended_tasks": 3 * len(compound_ids),
        "full_events": full_events,
    }
    start = time.perf_counter()
    with PoseDatabase(destination) as db:
        run_id = db.create_run(name="actual-application-storage-scaling", config=config)
        for offset in range(0, len(ids), batch_size):
            group = ids[offset : offset + batch_size]
            clock = time.perf_counter()
            frames = frames_from_source(source, group)
            payload = detailed_payload(source, group) if full_events else None
            metrics["source_read_seconds"] += time.perf_counter() - clock
            clock = time.perf_counter()
            db.insert_dataframe(pd.DataFrame(frames), interactions_by_pose=payload)
            metrics["public_insert_seconds"] += time.perf_counter() - clock
            size = file_sizes(destination)
            metrics["maximum_observed_open_logical_bytes"] = max(
                metrics["maximum_observed_open_logical_bytes"], size["logical_bytes"]
            )
            metrics["maximum_observed_open_allocated_bytes"] = max(
                metrics["maximum_observed_open_allocated_bytes"], size["allocated_bytes"]
            )
            clock = time.perf_counter()
            actual = db.query_poses(pose_id=group, include_mol=True, as_dataframe=True)
            byid = {f["pose_id"]: f for f in frames}
            assert set(actual.pose_id) == set(group)
            for row in actual.itertuples():
                f = byid[row.pose_id]
                for key in [
                    "receptor_id",
                    "ligand_id",
                    "engine",
                    "pose_rank",
                    "affinity",
                    "pose_metadata",
                    "score_data",
                    "score_metadata",
                ]:
                    assert getattr(row, key) == f[key], (row.pose_id, key)
                assert Chem.MolToSmiles(row.mol, True) == Chem.MolToSmiles(f["mol"], True), (
                    row.pose_id,
                    "graph",
                )
                assert atom_bond_identity(row.mol) == atom_bond_identity(f["mol"]), (
                    row.pose_id,
                    "atom/bond identity or ordering",
                )
                delta = float(
                    np.max(
                        np.abs(row.mol.GetConformer().GetPositions() - f["mol"].GetConformer().GetPositions())
                    )
                )
                assert delta < 1e-4
                metrics["max_coordinate_error_from_source_db_A"] = max(
                    metrics["max_coordinate_error_from_source_db_A"], delta
                )
            observed = event_counter(db.connection, group)
            if full_events:
                expected = event_counter(source, group)
                independent = raw_counter(frames, namespace, Path(source_path).parent)
                assert observed == expected == independent, ("event payload mismatch", offset)
            else:
                assert not observed
            metrics["events"] += sum(observed.values())
            metrics["batches"] += 1
            metrics["audit_seconds"] += time.perf_counter() - clock
        assert db.count_poses() == len(ids)
        assert db.connection.execute("SELECT COUNT(*) FROM interactions").fetchone()[0] == metrics["events"]
        assert db.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert not db.connection.execute("PRAGMA foreign_key_check").fetchall()
        stored_config = json.loads(
            db.connection.execute("SELECT config_json FROM runs WHERE run_id=?", (run_id,)).fetchone()[0]
        )
        assert stored_config == config
        assert (
            db.connection.execute("SELECT COUNT(*) FROM poses WHERE run_id IS NOT ?", (run_id,)).fetchone()[0]
            == 0
        )
        for table, key in [("ligands", "ligand_id"), ("receptors", "receptor_id"), ("engines", "engine")]:
            for observed in db.connection.execute("SELECT * FROM " + table):
                expected = source.execute(
                    "SELECT * FROM " + table + " WHERE " + key + "=?", (observed[key],)
                ).fetchone()
                assert expected is not None
                assert dict(observed) == dict(expected), (table, observed[key], "dimension metadata changed")
        metrics["open_before_close"] = file_sizes(destination)
    metrics["closed"] = file_sizes(destination)
    metrics["total_seconds"] = time.perf_counter() - start
    metrics["bytes_per_valid_pose"] = metrics["closed"]["logical_bytes"] / len(ids) if ids else None
    metrics["source_hash_unchanged"] = sha(source_path) == source_hash
    assert metrics["source_hash_unchanged"]
    source.close()
    raw_events.cache_clear()
    metrics["all_atom_bond_identities_and_order_audited"] = True
    metrics["all_dimension_metadata_audited"] = True
    metrics["all_pose_score_metadata_and_xyz_audited"] = True
    metrics["all_events_audited_against_raw_json"] = bool(full_events)
    metrics["source_parameter_history_preserved"] = True
    metrics["integrity"] = "ok"
    metrics["database_sha256"] = sha(destination)
    return metrics


def query_benchmark(source_path, destination, compound_ids, top10=False):
    import statistics

    source = read_only(source_path)
    marks = ",".join("?" for _ in compound_ids)
    fixed = compound_ids[:10]
    fixedmarks = ",".join("?" for _ in fixed)
    if top10:
        source.execute("CREATE TEMP VIEW poses AS SELECT * FROM main.poses WHERE pose_rank BETWEEN 1 AND 10")
    expected = {
        "rank1_6WA2": sorted(
            r[0]
            for r in source.execute(
                f"SELECT pose_id FROM poses WHERE ligand_id IN ({marks}) AND receptor_id='6WA2' AND"
                " pose_rank=1",
                compound_ids,
            )
        ),
        "hinge_all_ranks": sorted(
            r[0]
            for r in source.execute(
                "SELECT DISTINCT p.pose_id FROM poses p JOIN interactions i ON i.pose_db_id=p.pose_db_id"
                f" WHERE p.ligand_id IN ({marks}) AND i.residue_id='MET793.A' AND i.interaction_type IN"
                " ('HBDonor','HBAcceptor')",
                compound_ids,
            )
        ),
        "molecule_retrieval": sorted(
            r[0]
            for r in source.execute(f"SELECT pose_id FROM poses WHERE ligand_id IN ({fixedmarks})", fixed)
        ),
        "event_group_counts": [
            list(r)
            for r in source.execute(
                "SELECT p.receptor_id,i.interaction_type,COUNT(*) FROM interactions i JOIN poses p ON"
                f" p.pose_db_id=i.pose_db_id WHERE p.ligand_id IN ({marks}) GROUP BY"
                " p.receptor_id,i.interaction_type ORDER BY p.receptor_id,i.interaction_type",
                compound_ids,
            )
        ],
    }
    source.close()
    before = sha(destination)
    output = {}
    with PoseDatabase(destination, create=False) as db:
        functions = {
            "rank1_6WA2": lambda: db.query_poses(receptor_id="6WA2", pose_rank=1, include_mol=False),
            "hinge_all_ranks": lambda: db.query_poses(
                interaction_type=["HBDonor", "HBAcceptor"], residue_id="MET793.A", include_mol=False
            ),
            "molecule_retrieval": lambda: db.query_poses(ligand_id=fixed, include_mol=True),
            "event_group_counts": (
                lambda: db.connection.execute(
                    "SELECT p.receptor_id,i.interaction_type,COUNT(*) FROM interactions i JOIN poses p ON"
                    " p.pose_db_id=i.pose_db_id GROUP BY p.receptor_id,i.interaction_type ORDER BY"
                    " p.receptor_id,i.interaction_type"
                ).fetchall()
            ),
        }
        for name, call in functions.items():
            samples = []
            for repetition in range(8):
                start = time.perf_counter()
                values = call()
                elapsed = time.perf_counter() - start
                actual = (
                    [list(r) for r in values]
                    if name == "event_group_counts"
                    else sorted(r.pose_id for r in values)
                )
                assert actual == expected[name], (name, "query IDs/counts mismatch")
                if name == "molecule_retrieval":
                    assert all(r.mol is not None and r.mol.GetNumAtoms() > 0 for r in values)
                samples.append(elapsed)
            output[name] = {
                "count": len(expected[name]),
                "first_seconds": samples[0],
                "warm_seconds": samples[1:],
                "warm_median_seconds": statistics.median(samples[1:]),
                "warm_range_seconds": [min(samples[1:]), max(samples[1:])],
                "exact_every_repetition": True,
                "first_is_not_cold_cache": True,
            }
    assert sha(destination) == before, "Query changed database bytes"
    return output
