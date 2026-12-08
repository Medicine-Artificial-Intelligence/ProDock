"""Declared raw-source adapters and reusable reference for W1 (not the oracle)."""

from common import A, P, R, canon, read
import collections
import math
import struct


def context(workload):
    if workload == "application1000":
        protocol = read(A / "campaign_protocol.json")
        tasks = read(P / "task_facts.json")
        activities = read(A / "genotype_activity_context.json")
        pocket = read(A / "application_pocket_model.json")
        histories = {
            r: {
                "protocol": protocol,
                "receptor": r,
                "seeds": protocol["seeds"],
                "namespace_contract": "one campaign per receptor",
            }
            for r in protocol["receptors"]
        }
        return {
            "tasks": tasks,
            "activities": activities,
            "histories": histories,
            "pocket": pocket,
            "preparation": read(A / "preparation.json"),
            "invalid": read(P / "parser_failures.json"),
        }
    protocol = read(R / "biological_assay_protocol_v2.json")
    tasks = sorted(read(R / "biological_assay_campaign_v3/report.json")["results"], key=lambda t: t["id"])
    activities = [
        {**a, "compound_id": a["molecule_chembl_id"]}
        for a in read(R / "biological_source_audit_v2/activity_identity_audit.json")
    ]
    histories = {
        t["pdb_id"] + "@seed" + str(t["seed"]): {
            "protocol": protocol,
            "receptor": t["pdb_id"],
            "seed": t["seed"],
            "namespace_contract": "seed in receptor namespace; run_id alone is not a pose key",
        }
        for t in tasks
    }
    return {
        "tasks": tasks,
        "activities": activities,
        "histories": histories,
        "pocket": None,
        "preparation": [],
        "invalid": [],
    }


def batches(workload):
    from rdkit import Chem

    if workload == "application1000":
        for b in sorted((P / "batches").glob("*/*")):
            ev = read(b / "events.json")
            bad = {pid for e in read(b / "profile_errors.json") for pid in e.get("batch_pose_ids", [])}
            rows = []
            for m in Chem.SDMolSupplier(str(b / "poses.sdf"), removeHs=False, sanitize=False):
                assert m is not None
                pid = m.GetProp("_Name")
                state = "failed" if pid in bad or pid not in ev else "measured"
                rows.append({
                    "pose_id": pid,
                    "receptor_id": m.GetProp("receptor_id"),
                    "ligand_id": m.GetProp("compound_id"),
                    "engine": "smina",
                    "pose_rank": m.GetIntProp("pose_rank"),
                    "affinity": m.GetDoubleProp("affinity"),
                    "mol": m,
                    "pose_metadata": {
                        "profile_state": state,
                        "source_sdf": str(b / "poses.sdf"),
                        "source_events": str(b / "events.json"),
                    },
                    "events": ev.get(pid) if state == "measured" else None,
                })
            assert len({r["pose_id"] for r in rows}) == len(rows)
            yield rows
    else:
        C = R / "biological_assay_campaign_v3"
        for t in sorted(read(C / "report.json")["results"], key=lambda t: t["id"]):
            if t["state"] != "evaluated":
                continue
            data = read(C / t["id"] / "evaluated.json")
            valid = {p["rank"]: p for p in data["poses"] if p["valid"]}
            rows = []
            for m in Chem.SDMolSupplier(
                str((A.parent / "egfr48" / "poses" / (t["id"] + ".sdf"))), removeHs=True
            ):
                assert m is not None
                rank = m.GetIntProp("rank")
                p = valid[rank]
                mol = Chem.AddHs(m, addCoords=True)
                rows.append({
                    "pose_id": t["id"] + "_rank" + str(rank),
                    "receptor_id": t["pdb_id"] + "@seed" + str(t["seed"]),
                    "ligand_id": t["compound_id"],
                    "engine": "vina1.2.7-vinardo",
                    "pose_rank": rank,
                    "affinity": p["score"],
                    "mol": mol,
                    "pose_metadata": {
                        "profile_state": "measured" if p["hinge"] is not None else "failed",
                        "source_sdf": str((A.parent / "egfr48" / "poses" / (t["id"] + ".sdf"))),
                        "source_events": str(C / t["id"] / "evaluated.json"),
                    },
                    "events": p.get("events", []) if p["hinge"] is not None else None,
                })
            assert {r["pose_rank"] for r in rows} == set(valid)
            yield rows


def event_residue(e):
    return e.get("author_residue", e.get("protein_residue"))


def mol_payload(m):
    return {
        "atoms": [
            [
                a.GetAtomicNum(),
                a.GetIsotope(),
                a.GetFormalCharge(),
                str(a.GetChiralTag()),
                a.GetIsAromatic(),
                a.GetNumExplicitHs(),
                a.GetNumRadicalElectrons(),
                a.GetAtomMapNum(),
            ]
            for a in m.GetAtoms()
        ],
        "bonds": [
            [
                b.GetBeginAtomIdx(),
                b.GetEndAtomIdx(),
                str(b.GetBondType()),
                str(b.GetStereo()),
                list(b.GetStereoAtoms()),
                b.GetIsAromatic(),
                str(b.GetBondDir()),
            ]
            for b in m.GetBonds()
        ],
        "coordinates_A": [
            [struct.unpack("f", struct.pack("f", float(v)))[0] for v in xyz]
            for xyz in m.GetConformer().GetPositions()
        ],
    }


def selected(rows):
    groups = collections.defaultdict(list)
    for r in rows:
        if r["pose_rank"] == 1 and isinstance(r["affinity"], (int, float)) and math.isfinite(r["affinity"]):
            groups[r["receptor_id"]].append(r)
    return sorted(
        [
            r
            for group in groups.values()
            for r in sorted(group, key=lambda r: (r["affinity"], r["pose_id"]))[:10]
        ],
        key=lambda r: r["pose_id"],
    )


def contacts(r):
    return None if r["events"] is None else sorted({event_residue(e) for e in r["events"]})


def outside(r, ctx):
    if ctx["pocket"] is None:
        return None
    model = ctx["pocket"]
    mp = model["mappings"][r["receptor_id"]]
    pocket = model["pockets"]["5.0"]
    cs = contacts(r)
    if not pocket["usable"] or not mp["eligible_mapping"]:
        return {"state": "mapping_or_pocket_unavailable"}
    available = set(mp["mapping"].values())
    missing = sorted(set(pocket["residues"]) - available)
    if cs is None:
        return {
            "state": "profile_unavailable",
            "outside": None,
            "unmapped": None,
            "missing_pocket_residues": missing,
        }
    mapped = {mp["mapping"][c] for c in cs if c in mp["mapping"]}
    return {
        "state": "measured",
        "outside": sorted(mapped - set(pocket["residues"])),
        "unmapped": sorted(set(cs) - set(mp["mapping"])),
        "missing_pocket_residues": missing,
    }


def export_row(r):
    return {
        **{
            k: r[k]
            for k in [
                "pose_id",
                "receptor_id",
                "ligand_id",
                "engine",
                "pose_rank",
                "affinity",
                "pose_metadata",
            ]
        },
        "molecule": mol_payload(r["mol"]),
        "events": None if r["events"] is None else sorted(r["events"], key=canon),
    }


class Reference:
    def __init__(self, workload):
        self.ctx = context(workload)
        self.rows = {r["pose_id"]: r for b in batches(workload) for r in b}
        self.rank1 = sorted(
            (r for r in self.rows.values() if r["pose_rank"] == 1), key=lambda r: r["pose_id"]
        )
        self.shortlist = selected(self.rank1)
        self.outside = {pid: outside(r, self.ctx) for pid, r in self.rows.items()}
        self.contact_index = {pid: contacts(r) for pid, r in self.rows.items()}

    def query(self, name):
        if name == "T1":
            return [
                [
                    r["pose_id"],
                    r["receptor_id"],
                    r["ligand_id"],
                    r["affinity"],
                    r["pose_metadata"]["profile_state"],
                    None if r["events"] is None else len(r["events"]),
                    self.contact_index[r["pose_id"]],
                ]
                for r in self.rank1
            ]
        if name == "T2":
            return {
                "outside_pocket_supported": self.ctx["pocket"] is not None,
                "poses": [
                    [pid, self.rows[pid]["pose_metadata"]["profile_state"], self.outside[pid]]
                    for pid in sorted(self.rows)
                ],
                "tasks": self.ctx["tasks"],
                "preparation": self.ctx["preparation"],
                "invalid": self.ctx["invalid"],
            }
        if name == "T3":
            return self.ctx["histories"]
        if name == "T4":
            compounds = {r["ligand_id"] for r in self.shortlist}
            return sorted([a for a in self.ctx["activities"] if a["compound_id"] in compounds], key=canon)
        assert name == "T5"
        return [export_row(r) for r in self.shortlist]
