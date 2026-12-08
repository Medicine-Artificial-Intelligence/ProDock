"""Public PoseDatabase plus explicitly disclosed pocket/context analysis tables."""

from pathlib import Path
import json
from common import digest, filesizes
from workload import context, batches, event_residue, outside, export_row, canon
import collections
import time


class Store:
    def __init__(self, workload, path):
        import pandas as pd
        from prodock.database.pose_db import PoseDatabase

        self.path = Path(path)
        self.ctx = context(workload)
        self.db = PoseDatabase(path)
        self.times = {"raw_read": 0.0, "insert_and_index": 0.0, "precompute": 0.0}
        self.count = 0
        self.event_count = 0
        self.max_open = 0
        self.db.connection.executescript(
            "CREATE TABLE inspection_state(pose_id TEXT PRIMARY KEY, state TEXT NOT NULL, outside_json TEXT);"
            " CREATE TABLE inspection_context(key TEXT PRIMARY KEY,value_json TEXT NOT NULL);"
        )
        for key, value in self.ctx.items():
            self.db.connection.execute("INSERT INTO inspection_context VALUES(?,?)", (key, canon(value)))
        self.db.connection.commit()
        runs = {
            key: self.db.create_run(name=key, config=config) for key, config in self.ctx["histories"].items()
        }
        iterator = iter(batches(workload))
        while True:
            t = time.perf_counter()
            try:
                rows = next(iterator)
            except StopIteration:
                break
            self.times["raw_read"] += time.perf_counter() - t
            t = time.perf_counter()
            extras = []
            interactions = []
            for r in rows:
                extras.append(
                    (r["pose_id"], r["pose_metadata"]["profile_state"], canon(outside(r, self.ctx)))
                )
                occurrences = collections.Counter()
                for e in r["events"] or []:
                    kind = e["interaction"]
                    residue = event_residue(e)
                    ix = occurrences[kind, residue]
                    occurrences[kind, residue] += 1
                    md = e.get("metadata", {})
                    app = "protein_residue" in e
                    interactions.append({
                        "pose_id": r["pose_id"],
                        "interaction_type": kind,
                        "residue_id": residue,
                        "occurrence_index": ix,
                        "ligand_residue": e.get("ligand_residue"),
                        "ligand_atom_indices": (
                            e.get("ligand_atom_indices", [])
                            if app
                            else md.get("indices", {}).get("ligand", [])
                        ),
                        "protein_atom_indices": (
                            e.get("protein_atom_indices", [])
                            if app
                            else md.get("indices", {}).get("protein", [])
                        ),
                        "ligand_parent_atom_indices": (
                            e.get("ligand_parent_indices", [])
                            if app
                            else md.get("parent_indices", {}).get("ligand", [])
                        ),
                        "protein_parent_atom_indices": (
                            e.get("protein_parent_indices", [])
                            if app
                            else md.get("parent_indices", {}).get("protein", [])
                        ),
                        "distance": e.get("distance") if app else md.get("distance"),
                        "angle": e.get("angle") if app else md.get("angle"),
                        "metadata": {"raw_event": e},
                    })
            self.times["precompute"] += time.perf_counter() - t
            t = time.perf_counter()
            namespaces = {r["receptor_id"] for r in rows}
            assert len(namespaces) == 1
            self.db.active_run_id = runs[next(iter(namespaces))]
            self.db.insert_dataframe(
                pd.DataFrame([{k: v for k, v in r.items() if k != "events"} for r in rows]), replace=False
            )
            if interactions:
                self.db.insert_interactions(interactions, replace=False)
            self.db.connection.executemany("INSERT INTO inspection_state VALUES(?,?,?)", extras)
            self.db.connection.commit()
            self.times["insert_and_index"] += time.perf_counter() - t
            self.count += len(rows)
            self.event_count += len(interactions)
            self.max_open = max(self.max_open, filesizes(path)["logical"])
        assert self.db.count_poses() == self.count
        assert self.db.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert not self.db.connection.execute("PRAGMA foreign_key_check").fetchall()

    def short_ids(self):
        sql = """WITH ranks AS (SELECT p.pose_id,ROW_NUMBER() OVER (PARTITION BY p.receptor_id ORDER BY
s.affinity,p.pose_id) ord FROM poses p JOIN pose_scores s USING(pose_db_id) WHERE p.pose_rank=1 AND
s.affinity IS NOT NULL AND s.affinity>-1e308 AND s.affinity<1e308) SELECT pose_id FROM ranks WHERE
ord<=10 ORDER BY pose_id"""
        return [r[0] for r in self.db.connection.execute(sql)]

    def query(self, name):
        db = self.db.connection
        if name == "T1":
            rows = db.execute(
                "SELECT"
                " p.pose_id,p.receptor_id,p.ligand_id,s.affinity,a.state,COUNT(i.interaction_id),GROUP_CONCAT(DISTINCT"
                " i.residue_id) FROM poses p JOIN pose_scores s USING(pose_db_id) JOIN inspection_state a ON"
                " a.pose_id=p.pose_id LEFT JOIN interactions i USING(pose_db_id) WHERE p.pose_rank=1 GROUP BY"
                " p.pose_id ORDER BY p.pose_id"
            )
            return [
                [
                    pid,
                    rec,
                    cid,
                    score,
                    state,
                    n if state == "measured" else None,
                    sorted(cs.split(",")) if cs else ([] if state == "measured" else None),
                ]
                for pid, rec, cid, score, state, n, cs in rows
            ]
        if name == "T2":
            ctx = {k: json.loads(v) for k, v in db.execute("SELECT key,value_json FROM inspection_context")}
            return {
                "outside_pocket_supported": ctx["pocket"] is not None,
                "poses": [
                    [pid, state, json.loads(value)]
                    for pid, state, value in db.execute("SELECT * FROM inspection_state ORDER BY pose_id")
                ],
                "tasks": ctx["tasks"],
                "preparation": ctx["preparation"],
                "invalid": ctx["invalid"],
            }
        if name == "T3":
            return {
                n: json.loads(v) for n, v in db.execute("SELECT name,config_json FROM runs ORDER BY name")
            }
        if name == "T4":
            ids = self.short_ids()
            marks = ",".join("?" for _ in ids)
            cids = {r[0] for r in db.execute(f"SELECT ligand_id FROM poses WHERE pose_id IN ({marks})", ids)}
            activities = json.loads(
                db.execute("SELECT value_json FROM inspection_context WHERE key='activities'").fetchone()[0]
            )
            return sorted([a for a in activities if a["compound_id"] in cids], key=canon)
        assert name == "T5"
        ids = self.short_ids()
        rows = self.db.query_poses(pose_id=ids, include_mol=True)
        ev = collections.defaultdict(list)
        for e in self.db.query_interactions(pose_id=ids):
            ev[e.pose_id].append(e.metadata["raw_event"])
        values = []
        for row in sorted(rows, key=lambda r: r.pose_id):
            r = {
                k: getattr(row, k)
                for k in [
                    "pose_id",
                    "receptor_id",
                    "ligand_id",
                    "engine",
                    "pose_rank",
                    "affinity",
                    "pose_metadata",
                    "mol",
                ]
            }
            r["events"] = ev[row.pose_id] if row.pose_metadata["profile_state"] == "measured" else None
            values.append(export_row(r))
        return values

    def verify_all(self, expected):
        """Digest all public rows, including molecular payloads, independently of T1-T5."""
        ids = [r[0] for r in self.db.connection.execute("SELECT pose_id FROM poses ORDER BY pose_id")]
        hashes = {}
        for offset in range(0, len(ids), 128):
            group = ids[offset : offset + 128]
            ev = collections.defaultdict(list)
            ordinals = collections.defaultdict(list)
            for e in self.db.query_interactions(pose_id=group):
                raw = e.metadata["raw_event"]
                md = raw.get("metadata", {})
                app = "protein_residue" in raw
                assert e.interaction_type == raw["interaction"] and e.residue_id == event_residue(raw)
                assert e.ligand_residue == raw.get("ligand_residue")
                for attr, raw_key, section, side in [
                    ("ligand_atom_indices", "ligand_atom_indices", "indices", "ligand"),
                    ("protein_atom_indices", "protein_atom_indices", "indices", "protein"),
                    ("ligand_parent_atom_indices", "ligand_parent_indices", "parent_indices", "ligand"),
                    ("protein_parent_atom_indices", "protein_parent_indices", "parent_indices", "protein"),
                ]:
                    wanted = raw.get(raw_key) if app else md.get(section, {}).get(side)
                    assert getattr(e, attr) == (wanted or []), (e.pose_id, attr)
                for attr in ["distance", "angle"]:
                    assert getattr(e, attr) == (raw.get(attr) if app else md.get(attr))
                ordinals[e.pose_id, e.interaction_type, e.residue_id].append(e.occurrence_index)
                ev[e.pose_id].append(raw)
            assert all(sorted(v) == list(range(len(v))) for v in ordinals.values())
            for r in self.db.query_poses(pose_id=group, include_mol=True):
                row = {
                    k: getattr(r, k)
                    for k in [
                        "pose_id",
                        "receptor_id",
                        "ligand_id",
                        "engine",
                        "pose_rank",
                        "affinity",
                        "pose_metadata",
                        "mol",
                    ]
                }
                row["events"] = ev[r.pose_id] if r.pose_metadata["profile_state"] == "measured" else None
                hashes[r.pose_id] = digest(export_row(row))
        assert hashes == expected, "full molecular/event payload mismatch"

    def close(self):
        self.db.close()
