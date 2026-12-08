import collections
import json
import zlib
from rdkit import Chem
from workload import event_residue, mol_payload
from comparison_common import (
    canon,
    comparison,
    cutoff,
    digest,
    evidence,
    fields,
    read,
    request,
    rules,
    sha,
    write,
)

import sqlite3
import argparse
import base64
import pandas as pd

SEL = [
    "pose_id",
    "receptor_id",
    "ligand_id",
    "affinity",
    "contact_state",
    "matching_events",
    "unresolved_geometry_events",
    "stored_events",
    "evidence_complete",
]


def canonical_selection(frame):
    return sorted(frame[SEL].to_dict("records"), key=lambda r: r["pose_id"])


def metadata(r):
    return {
        **r["pose_metadata"],
        "interaction_analysis": {
            "status": ("complete" if r["events"] else "empty") if r["events"] is not None else "failed",
            "write_mode": "replace",
            "format": "detail",
            "event_count": len(r["events"] or []),
        },
    }


def interaction_rows(rows):
    out = []
    for r in rows:
        cc = collections.Counter()
        for e in r["events"] or []:
            f = fields(e)
            k = (f["interaction_type"], f["residue_id"])
            ix = cc[k]
            cc[k] += 1
            out.append(dict(pose_id=r["pose_id"], occurrence_index=ix, metadata={"raw_event": e}, **f))
    return out


class ProDock:
    def __init__(self, path, ctx):
        from prodock.database import PoseDatabase, PoseQuery

        self.path = path
        self.ctx = ctx
        self.db = PoseDatabase(path / "prodock.db")
        self.query = PoseQuery(connection=self.db.connection)
        self.runs = {
            key: self.db.create_run(name=key, config=value) for key, value in ctx["histories"].items()
        }

    def add(self, rows):
        # Each original batch belongs to one receptor; all rows preserve their original IDs.
        assert len({r["receptor_id"] for r in rows}) == 1
        self.db.active_run_id = self.runs[rows[0]["receptor_id"]]
        records = [
            {**{k: v for k, v in r.items() if k != "events"}, "pose_metadata": metadata(r)} for r in rows
        ]
        self.db.insert_dataframe(pd.DataFrame(records), replace=False)
        events = interaction_rows(rows)
        if events:
            self.db.insert_interactions(events, replace=False)
        self.db.connection.commit()

    def selection(self, bound=None):
        return canonical_selection(self.query.investigate_contacts(**request(self.ctx, bound)))

    def task(self, name, dest):
        if name == "missing":
            return canonical_selection(
                self.query.investigate_contacts(**request(self.ctx), contact_state="absent")
            )
        if name == "compare":
            f = self.query.compare_contacts(**request(self.ctx))
            return [
                [str(cid), [[rec, str(row[rec])] for rec in rules(self.ctx)]]
                for cid, row in f.sort_index().iterrows()
            ]
        if name == "changed_rule":
            return self.selection(3.0)
        if name == "geometry":
            selected = self.selection(3.5)
            result = []
            for rec, rule in request(self.ctx, 3.5)["contacts_by_receptor"].items():
                ids = [r["pose_id"] for r in selected if r["receptor_id"] == rec]
                if ids:
                    for e in self.db.query_interactions(pose_id=ids, **rule):
                        result.append([e.pose_id, e.metadata["raw_event"]])
            return {"selection": selected, "events": sorted(result, key=canon)}
        assert name == "export"
        self.query.export_investigation(dest, **request(self.ctx))
        # Semantic readback deliberately outside the timed export; worker invokes separately.
        return dest

    def export_readback(self, dest):
        from prodock.database.serialization import deserialize_mol

        poses = [json.loads(s) for s in (dest / "poses.jsonl").read_text().splitlines()]
        events = collections.defaultdict(list)
        for line in (dest / "events.jsonl").read_text().splitlines():
            e = json.loads(line)
            events[e["pose_db_id"]].append(json.loads(e["metadata_json"])["raw_event"])
        result = []
        for p in poses:
            md = json.loads(p["metadata_json"])
            md.pop("interaction_analysis")
            r = {k: p[k] for k in ["pose_id", "receptor_id", "ligand_id", "engine", "pose_rank", "affinity"]}
            r.update(
                mol=deserialize_mol(base64.b64decode(p["mol_blob"]), compressed=bool(p["mol_is_compressed"])),
                pose_metadata=md,
                events=events[p["pose_db_id"]] if md["profile_state"] == "measured" else None,
            )
            result.append(evidence(r))
        manifest = read(dest / "manifest.json")
        assert all(sha(dest / k) == v["sha256"] for k, v in manifest["files"].items())
        provenance = read(dest / "provenance.json")
        assert (
            {r["name"]: json.loads(r["config_json"]) for r in provenance["runs"]}
            == {k: v for k, v in self.ctx["histories"].items() if any(r["receptor_id"] == k for r in result)}
        )
        return sorted(result, key=lambda r: r["pose_id"])

    def verify(self, expected):
        actual = {}
        ids = [r[0] for r in self.db.connection.execute("SELECT pose_id FROM poses ORDER BY pose_id")]
        for start in range(0, len(ids), 128):
            chunk = ids[start : start + 128]
            events = collections.defaultdict(list)
            for e in self.db.query_interactions(pose_id=chunk):
                raw = e.metadata["raw_event"]
                f = fields(raw)
                for k, v in f.items():
                    assert getattr(e, k) == v, (k, e.pose_id)
                events[e.pose_id].append(raw)
            for p in self.db.query_poses(pose_id=chunk, include_mol=True):
                r = {
                    k: getattr(p, k)
                    for k in [
                        "pose_id",
                        "receptor_id",
                        "ligand_id",
                        "engine",
                        "pose_rank",
                        "affinity",
                        "mol",
                        "pose_metadata",
                    ]
                }
                r["pose_metadata"] = dict(r["pose_metadata"])
                r["pose_metadata"].pop("interaction_analysis")
                r["events"] = events[p.pose_id] if r["pose_metadata"]["profile_state"] == "measured" else None
                actual[p.pose_id] = digest(evidence(r))
        assert actual == expected
        assert self.db.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert not self.db.connection.execute("PRAGMA foreign_key_check").fetchall()

    def close(self):
        self.db.close()


class Adapted:
    def __init__(self, path, ctx, kind):
        self.path = path
        self.ctx = ctx
        self.kind = kind
        self.batch = 0
        self.count = 0
        self.con = sqlite3.connect(path / "analysis_cache.db")
        self.con.executescript("""PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
   CREATE TABLE poses(pid TEXT PRIMARY KEY,rec TEXT,cid TEXT,engine TEXT,rank INTEGER,
   score REAL,measured INTEGER,meta TEXT,mol BLOB);
   CREATE TABLE events(pid TEXT,typ TEXT,res TEXT,dist REAL,raw TEXT);
   CREATE INDEX pose_search ON poses(rec,rank,score);
   CREATE INDEX event_pose ON events(pid);
   CREATE INDEX event_contact ON events(res,typ,dist,pid);
   CREATE TABLE contexts(key TEXT PRIMARY KEY,value TEXT);""")
        self.con.executemany("INSERT INTO contexts VALUES(?,?)", [(k, canon(v)) for k, v in ctx.items()])
        self.con.commit()
        if kind == "easydock_adapter":
            from easydock.database import create_db, insert_db, set_variable
            from easydock.easydock_plif import insert_plif_data

            self.insert_db = insert_db
            self.insert_plif = insert_plif_data
            create_db(
                str(path / "easydock.db"),
                argparse.Namespace(
                    shared_input=True,
                    analysis_adapter="indexed full-detail sidecar",
                    workload_histories=ctx["histories"],
                ),
            )
            self.native = sqlite3.connect(path / "easydock.db")
            self.native.execute("PRAGMA journal_mode=WAL")
            self.native.execute("PRAGMA synchronous=NORMAL")
            set_variable(self.native, "database", "raw_format", "sdf")
        else:
            from scripts.utilities.fast_sdf_writer import fast_write_sdf

            self.writer = fast_write_sdf

    def add(self, rows):
        # Both alternative arms receive the same bounded indexed full-detail cache.
        records = []
        events = []
        for r in rows:
            records.append((
                r["pose_id"],
                r["receptor_id"],
                r["ligand_id"],
                r["engine"],
                r["pose_rank"],
                r["affinity"],
                int(r["events"] is not None),
                canon(r["pose_metadata"]),
                zlib.compress(r["mol"].ToBinary(Chem.PropertyPickleOptions.AllProps)),
            ))
            for e in r["events"] or []:
                f = fields(e)
                events.append((r["pose_id"], f["interaction_type"], f["residue_id"], f["distance"], canon(e)))
        self.con.executemany("INSERT INTO poses VALUES(?,?,?,?,?,?,?,?,?)", records)
        self.con.executemany("INSERT INTO events VALUES(?,?,?,?,?)", events)
        self.con.commit()
        if self.kind == "easydock_adapter":
            native = []
            bits = []
            for r in rows:
                self.count += 1
                m = Chem.Mol(r["mol"])
                m.SetProp("_Name", r["pose_id"])
                block = Chem.MolToMolBlock(m) + "\n"
                native.append((r["pose_id"], 0, r["affinity"], block, block + "$$$$\n"))
                bits.append({
                    "rowid": self.count,
                    "pose": 1,
                    **{
                        event_residue(e).strip().lower() + "." + e["interaction"].strip().lower(): True
                        for e in r["events"] or []
                    },
                })
            assert self.insert_db(
                self.native, native, ["id", "stereo_id", "docking_score", "mol_block", "raw_block"]
            ) == len(rows)
            self.insert_plif(self.native, pd.DataFrame(bits).fillna(False))
        else:
            f = pd.DataFrame([
                {
                    "Pose ID": r["pose_id"],
                    "Molecule": r["mol"],
                    "affinity": str(r["affinity"]),
                    "receptor": r["receptor_id"],
                }
                for r in rows
            ])
            self.writer(
                f,
                self.path / f"poses_{self.batch:05d}.sdf",
                molColName="Molecule",
                idName="Pose ID",
                properties=["affinity", "receptor"],
                n_cpus=4,
                batch_size=256,
            )
            f.drop(columns="Molecule").to_csv(self.path / f"scores_{self.batch:05d}.csv", index=False)
        self.batch += 1

    def selection(self, bound=None):
        result = []
        for rec, rule in rules(self.ctx).items():
            params = [rule["residue_id"], *rule["interaction_type"]]
            predicate = "e.res=? AND e.typ IN (?,?)"
            if bound is None:
                expr = f"SUM(CASE WHEN {predicate} THEN 1 ELSE 0 END)"
                unknown = "0"
            else:
                expr = f"SUM(CASE WHEN {predicate} AND e.dist<=? THEN 1 ELSE 0 END)"
                params.append(bound)
                unknown = f"SUM(CASE WHEN {predicate} AND e.dist IS NULL THEN 1 ELSE 0 END)"
                params.extend([rule["residue_id"], *rule["interaction_type"]])
            sql = (
                f"SELECT p.pid,p.cid,p.score,p.measured,COUNT(e.pid),{expr},{unknown} FROM poses p LEFT JOIN"
                " events e ON e.pid=p.pid WHERE p.rec=? AND p.rank=1 AND p.score<=? GROUP BY p.pid"
            )
            for pid, cid, score, measured, total, n, unk in self.con.execute(
                sql, params + [rec, cutoff(self.ctx)]
            ):
                result.append(
                    dict(
                        pose_id=pid,
                        receptor_id=rec,
                        ligand_id=cid,
                        affinity=score,
                        contact_state="present" if n else "absent" if measured and not unk else "unknown",
                        matching_events=n,
                        unresolved_geometry_events=unk,
                        stored_events=total,
                        evidence_complete=bool(measured),
                    )
                )
        return sorted(result, key=lambda r: r["pose_id"])

    def task(self, name, dest):
        if name == "missing":
            return [r for r in self.selection() if r["contact_state"] == "absent"]
        if name == "compare":
            return comparison(self.selection(), self.ctx)
        if name == "changed_rule":
            return self.selection(3.0)
        if name == "geometry":
            rows = []
            for rec, rule in rules(self.ctx).items():
                for pid, raw in self.con.execute(
                    "SELECT p.pid,e.raw FROM poses p JOIN events e ON p.pid=e.pid WHERE p.rec=? AND p.rank=1"
                    " AND p.score<=? AND e.res=? AND e.typ IN (?,?) AND e.dist<=3.5",
                    [rec, cutoff(self.ctx), rule["residue_id"], *rule["interaction_type"]],
                ):
                    rows.append([pid, json.loads(raw)])
            return dict(selection=self.selection(3.5), events=sorted(rows, key=canon))
        assert name == "export"
        dest.mkdir()
        ids = [r["pose_id"] for r in self.selection()]
        with (dest / "evidence.jsonl").open("w") as f:
            for r in self.rows(ids):
                f.write(canon(evidence(r)) + "\n")
        write(dest / "provenance.json", self.ctx["histories"])
        write(dest / "request.json", request(self.ctx))
        write(dest / "manifest.json", {p.name: sha(p) for p in sorted(dest.iterdir())})
        return dest

    def rows(self, ids=None):
        if ids is None:
            ids = [r[0] for r in self.con.execute("SELECT pid FROM poses ORDER BY pid")]
        for start in range(0, len(ids), 256):
            part = ids[start : start + 256]
            marks = ",".join("?" for _ in part)
            events = collections.defaultdict(list)
            for pid, raw in self.con.execute(f"SELECT pid,raw FROM events WHERE pid IN ({marks})", part):
                events[pid].append(json.loads(raw))
            for pid, rec, cid, engine, rank, score, measured, meta, mol in self.con.execute(
                f"SELECT * FROM poses WHERE pid IN ({marks}) ORDER BY pid", part
            ):
                yield dict(
                    pose_id=pid,
                    receptor_id=rec,
                    ligand_id=cid,
                    engine=engine,
                    pose_rank=rank,
                    affinity=score,
                    pose_metadata=json.loads(meta),
                    mol=Chem.Mol(zlib.decompress(mol)),
                    events=events[pid] if measured else None,
                )

    def export_readback(self, dest):
        assert all(sha(dest / k) == v for k, v in read(dest / "manifest.json").items())
        assert read(dest / "provenance.json") == self.ctx["histories"]
        return sorted(
            [json.loads(s) for s in (dest / "evidence.jsonl").read_text().splitlines()],
            key=lambda r: r["pose_id"],
        )

    def verify(self, expected):
        actual = {r["pose_id"]: digest(evidence(r)) for r in self.rows()}
        assert actual == expected
        assert self.con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    def native_verify(self, oracle):
        # Verify every convenience molecular output plus native contact projection.
        expected = {r["pose_id"]: (r["affinity"], mol_payload(r["mol"])) for r in self.rows()}
        seen = set()
        max_delta = 0.0
        if self.kind == "easydock_adapter":

            def output():
                for pid, score, block in self.native.execute("SELECT id,docking_score,mol_block FROM mols"):
                    yield pid, score, Chem.MolFromMolBlock(block, removeHs=False, sanitize=False)

            cs = collections.defaultdict(list)
            for pid, contact in self.native.execute(
                "SELECT m.id,n.contact_name FROM plif_res r JOIN mols m ON m.rowid=r.mols_rowid JOIN"
                " plif_names n ON n.plif_id=r.plif_id"
            ):
                cs[pid].append(contact)
            assert {pid: digest(sorted(cs[pid])) for pid in expected} == oracle["native_contacts"]
        else:

            def output():
                for path in sorted(self.path.glob("poses_*.sdf")):
                    for m in Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False):
                        assert m is not None
                        yield m.GetProp("_Name"), float(m.GetProp("affinity")), m

            csv = {
                str(r["Pose ID"]): float(r["affinity"])
                for path in sorted(self.path.glob("scores_*.csv"))
                for r in pd.read_csv(path).to_dict("records")
            }
            assert csv == {k: v[0] for k, v in expected.items()}
        for pid, score, mol in output():
            assert mol is not None and pid not in seen
            seen.add(pid)
            want = expected[pid]
            got = mol_payload(mol)
            assert score == want[0]
            # SDF is a rounded convenience view; full precision and all graph fields verified in cache above.
            assert [a[:3] for a in got["atoms"]] == [a[:3] for a in want[1]["atoms"]]
            assert sorted([sorted(b[:2]) for b in got["bonds"]]) == sorted(
                [sorted(b[:2]) for b in want[1]["bonds"]]
            )
            delta = max(
                abs(a - b)
                for xyz, wxyz in zip(got["coordinates_A"], want[1]["coordinates_A"])
                for a, b in zip(xyz, wxyz)
            )
            max_delta = max(max_delta, delta)
            assert delta < 0.0001, (pid, delta)
        assert seen == set(expected)
        return dict(poses=len(seen), native_coordinate_max_abs_delta_A=max_delta, full_cache_exact=True)

    def close(self):
        self.con.close()
        if self.kind == "easydock_adapter":
            self.native.close()
