"""W2v4: fixed retained coordinates with explicit boundary adjudication."""

from pathlib import Path
import json
import sys
import time
from common import A, P, canon, digest, filesizes, read, sha, write
import collections


def main():
    start = time.perf_counter()
    spec = read(sys.argv[1])
    out = Path(spec["output"])
    out.mkdir()
    import pandas as pd
    import numpy as np
    from prodock.database.pose_db import PoseDatabase
    from store_benchmark import (
        read_only,
        frames_from_source,
        source_namespace,
        event_counter,
        raw_counter,
        atom_bond_identity,
    )
    from store_benchmark import map_event
    from profile_store import clean, profile_states, raw_event_key
    from isolated_profile import extract, close_pool
    from scaling_boundary_audit_v4 import audit_deltas, fresh_query_benchmark

    stages = {
        k: 0.0
        for k in [
            "read",
            "profile",
            "author_normalization",
            "public_insertion",
            "fixed_queries",
            "verification",
        ]
    }
    source = read_only(P / "application.sqlite")
    names = spec["compound_ids"]
    marks = ",".join("?" for _ in names)
    ids = [
        r[0]
        for r in source.execute(
            f"SELECT pose_id FROM poses WHERE ligand_id IN ({marks}) ORDER BY pose_id", names
        )
    ]
    namespace, provenance = source_namespace(source)
    receptors = {k: str(A / "receptors" / (k + ".pdb")) for k in namespace}
    task_ledger = [t for t in read(P / "task_facts.json") if t["compound_id"] in set(names)]
    assert len(task_ledger) == 3 * len(names)
    signatures = {}
    states_all = {}
    events_n = 0
    max_open = 0
    max_delta = 0.0
    effective = []
    historical_exact = 0
    historical_total = 0
    max_geometry_delta = 0.0
    boundary_changes = []
    query_ids = {k: [] for k in ["rank1_6WA2", "hinge_all_ranks", "molecule_retrieval"]}
    event_groups = collections.Counter()
    with PoseDatabase(out / "store.db") as db:
        db.create_run(
            name="W2-fixed-output",
            config={
                "source": str(P / "application.sqlite"),
                "compound_ids": names,
                "workers": spec["workers"],
                "namespace": provenance,
                "source_runs": [dict(r) for r in source.execute("SELECT * FROM runs ORDER BY run_id")],
                "coordinate_contract": (
                    "reprofile retained float32 coordinates; historical events preserved separately; boundary"
                    " changes adjudicated"
                ),
            },
        )
        db.connection.execute("CREATE TABLE task_ledger(task_id TEXT PRIMARY KEY, record_json TEXT NOT NULL)")
        db.connection.executemany(
            "INSERT INTO task_ledger VALUES(?,?)", [(t["task_id"], canon(t)) for t in task_ledger]
        )
        db.connection.commit()
        for offset in range(0, len(ids), 512):
            batch = ids[offset : offset + 512]
            t = time.perf_counter()
            frames = frames_from_source(source, batch)
            stages["read"] += time.perf_counter() - t
            before = {
                f["pose_id"]: np.array(f["mol"].GetConformer().GetPositions(), copy=True) for f in frames
            }
            t = time.perf_counter()
            res = extract(
                pd.DataFrame(frames),
                receptors,
                count=True,
                drop_empty=False,
                receptor_guess_bonds=False,
                n_jobs=spec["workers"],
                batch_size=64,
                pose_id_col="pose_id",
                progress=False,
                fail_fast=False,
                include_interaction_events=True,
                ultra_safe=False,
            )
            stages["profile"] += time.perf_counter() - t
            assert res.settings["effective_n_jobs"] == spec["workers"]
            effective.append(res.settings["effective_n_jobs"])
            t = time.perf_counter()
            events = clean(res.interaction_dict())
            states = profile_states(batch, events, set(res.summary_df.pose_id), clean(res.errors))
            payload = {}
            for f in frames:
                pid = f["pose_id"]
                assert states[pid] == f["pose_metadata"]["profile_state"], (pid, "failure state changed")
                old = events.get(pid)
                es = None if old is None else [map_event(e, namespace[f["receptor_id"]]) for e in old]
                inverse = {v: k for k, v in namespace[f["receptor_id"]].items()}
                if es is not None:
                    assert [map_event(e, inverse) for e in es] == old
                events[pid] = es
                if f["pose_rank"] == 1 and f["receptor_id"] == "6WA2":
                    query_ids["rank1_6WA2"].append(pid)
                if f["ligand_id"] in names[:10]:
                    query_ids["molecule_retrieval"].append(pid)
                if any(
                    e["protein_residue"] == "MET793.A" and e["interaction"] in ["HBDonor", "HBAcceptor"]
                    for e in es or []
                ):
                    query_ids["hinge_all_ranks"].append(pid)
                for e in es or []:
                    event_groups[f["receptor_id"], e["interaction"]] += 1
                f["pose_metadata"] = {
                    **f["pose_metadata"],
                    "reprofiled_context": {
                        "coordinate_source": "retained float32",
                        "event_count": None if es is None else len(es),
                        "historical_event_count": f["pose_metadata"]["raw_event_count"],
                        "historical_event_file": f["pose_metadata"]["raw_profile_file"],
                    },
                }
                if states[pid] == "measured":
                    bytype = {}
                    for e in es or []:
                        val = {
                            "protein_residue": e["protein_residue"],
                            "ligand_residue": e.get("ligand_residue"),
                            "distance": e.get("distance"),
                            "angle": e.get("angle"),
                            "indices": {
                                "ligand": e.get("ligand_atom_indices") or [],
                                "protein": e.get("protein_atom_indices") or [],
                            },
                            "parent_indices": {
                                "ligand": e.get("ligand_parent_indices") or [],
                                "protein": e.get("protein_parent_indices") or [],
                            },
                            "metadata": e.get("metadata") or {},
                        }
                        bytype.setdefault(e["interaction"], {}).setdefault(e["protein_residue"], []).append(
                            val
                        )
                    payload[pid] = bytype
            stages["author_normalization"] += time.perf_counter() - t
            t = time.perf_counter()
            db.insert_dataframe(pd.DataFrame(frames), interactions_by_pose=payload)
            stages["public_insertion"] += time.perf_counter() - t
            max_open = max(max_open, filesizes(out / "store.db")["logical"])
            t = time.perf_counter()
            actual = event_counter(db.connection, batch)
            raw = raw_counter(frames, namespace, A)
            expected = collections.Counter(
                raw_event_key(pid, e)
                for pid, es in events.items()
                if states[pid] == "measured"
                for e in es or []
            )
            assert actual == expected, ("fresh profile to public insertion mismatch", offset)
            assert raw == event_counter(source, batch), ("historical source to original raw mismatch", offset)

            # Historical profiling used pre-storage double coordinates. The measured
            # input is the retained float32 store: geometry is recomputed, never copied.
            # Independently adjudicate only coordinate-induced VdW boundary crossings;
            # every other discrete difference still stops execution.
            def groups(counter):
                g = collections.defaultdict(list)
                for key, n in counter.items():
                    value = json.loads(key)
                    g[canon(value[:8])].extend([value[8:]] * n)
                return {key: sorted(vals, key=canon) for key, vals in g.items()}

            old_groups, new_groups = groups(raw), groups(actual)
            changes = audit_deltas(old_groups, new_groups, frames, receptors)
            boundary_changes.extend(changes)

            def numerical_difference(a, b):
                if isinstance(a, dict):
                    assert isinstance(b, dict) and a.keys() == b.keys()
                    return max([numerical_difference(a[k], b[k]) for k in a] or [0.0])
                if isinstance(a, list):
                    assert isinstance(b, list) and len(a) == len(b)
                    return max([numerical_difference(x, y) for x, y in zip(a, b)] or [0.0])
                if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    return abs(a - b)
                assert a == b
                return 0.0

            for key in old_groups.keys() & new_groups.keys():
                assert len(old_groups[key]) == len(new_groups[key]), (
                    "historical event multiplicity changed",
                    key,
                )
                max_geometry_delta = max(
                    max_geometry_delta, numerical_difference(old_groups[key], new_groups[key])
                )
            historical_exact += sum((raw & actual).values())
            historical_total += sum(raw.values())
            write(out / f"events_{offset:06d}.json", events)
            got = db.query_poses(pose_id=batch, include_mol=True, as_dataframe=True)
            byid = {f["pose_id"]: f for f in frames}
            assert set(got.pose_id) == set(batch)
            for row in got.itertuples():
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
                assert atom_bond_identity(row.mol) == atom_bond_identity(f["mol"])
                assert np.array_equal(before[row.pose_id], f["mol"].GetConformer().GetPositions())
                delta = float(np.max(np.abs(row.mol.GetConformer().GetPositions() - before[row.pose_id])))
                max_delta = max(max_delta, delta)
                assert delta < 1e-4
            for pid in batch:
                signatures[pid] = digest(sorted(raw_event_key(pid, e) for e in events.get(pid) or []))
            events_n += sum(actual.values())
            states_all.update(states)
            stages["verification"] += time.perf_counter() - t
        t = time.perf_counter()
        close_pool()
        stages["profile"] += time.perf_counter() - t
        t = time.perf_counter()
        assert db.count_poses() == len(ids)
        assert db.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert not db.connection.execute("PRAGMA foreign_key_check").fetchall()
        assert db.connection.execute("SELECT COUNT(*) FROM task_ledger").fetchone()[0] == len(task_ledger)
        stages["verification"] += time.perf_counter() - t
        open_before_close = filesizes(out / "store.db")
    source.close()
    t = time.perf_counter()
    expected = {k: sorted(v) for k, v in query_ids.items()}
    expected["event_group_counts"] = [
        [rec, kind, count] for (rec, kind), count in sorted(event_groups.items())
    ]
    write(out / "query_expectations.json", expected)
    queries = fresh_query_benchmark(out / "store.db", names, expected)
    stages["fixed_queries"] += time.perf_counter() - t
    signature = {"events": signatures, "states": states_all, "tasks": task_ledger}
    write(out / "signature.json", signature)
    report = {
        "passed": True,
        "size": len(names),
        "workers": spec["workers"],
        "effective_workers": sorted(set(effective)),
        "poses": len(ids),
        "events": events_n,
        "states": dict(collections.Counter(states_all.values())),
        "intended_tasks": len(task_ledger),
        "task_states": dict(collections.Counter(t["engine_state"] for t in task_ledger)),
        "stage_seconds": stages,
        "worker_total_seconds": time.perf_counter() - start,
        "queries": queries,
        "signature_sha256": sha(out / "signature.json"),
        "max_coordinate_delta_A": max_delta,
        "closed_store": filesizes(out / "store.db"),
        "open_before_close": open_before_close,
        "max_observed_open_bytes": max_open,
        "engine_launches": 0,
        "profiling_adapter": (
            "isolated_profile wrapping installed public serial API; process pool explicitly joined"
        ),
        "new_profiles_equal_raw_events_and_source_database": True,
    }
    report["signature_sha256"] = digest(signature)
    report["historical_raw_comparison"] = {
        "identities_and_multiplicities_exact": not boundary_changes,
        "events": historical_total,
        "bitwise_identical_full_payloads": historical_exact,
        "maximum_absolute_numeric_metadata_difference": max_geometry_delta,
        "reason": (
            "Historical coordinates differ from retained float32; common-identity geometry changes recorded"
            " and every discrete change must independently straddle an unchanged VdW cutoff under"
            " archived/stored coordinates."
        ),
    }
    report["new_profiles_equal_raw_events_and_source_database"] = False
    report["historical_boundary_changes"] = {
        "all_adjudicated": True,
        "gained": sum(
            x["fresh_occurrences"] - x["historical_occurrences"]
            for x in boundary_changes
            if x["fresh_occurrences"] > x["historical_occurrences"]
        ),
        "lost": sum(
            x["historical_occurrences"] - x["fresh_occurrences"]
            for x in boundary_changes
            if x["historical_occurrences"] > x["fresh_occurrences"]
        ),
        "records": boundary_changes,
        "sha256": digest(boundary_changes),
    }
    assert (
        events_n
        == historical_total
        + report["historical_boundary_changes"]["gained"]
        - report["historical_boundary_changes"]["lost"]
    )
    report["fresh_profile_payload_exact_after_public_storage"] = True
    report["historical_raw_events_exact_in_source_database"] = True
    write(out / "report.json", report)
    print(
        canon({
            "passed": True,
            "size": len(names),
            "workers": spec["workers"],
            "poses": len(ids),
            "events": events_n,
        })
    )


if __name__ == "__main__":
    main()
