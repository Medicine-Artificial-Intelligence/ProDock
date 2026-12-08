"""Independent W1 oracle: no benchmark-reader/query or ProDock imports.

Uses a forward SDF reader, explicit record loops, and separately implemented
task predicates. Only serialization/hash utilities are shared.
"""

from pathlib import Path
import sys
from common import A, P, R, canon, digest, read, write
import math
import struct
import collections


def build(workload, destination):
    from rdkit import Chem

    destination = Path(destination)
    destination.mkdir()
    records = {}
    maxdelta = 0.0

    def molecule(m):
        nonlocal maxdelta
        atoms = []
        bonds = []
        xyz = []
        for a in m.GetAtoms():
            atoms.append([
                a.GetAtomicNum(),
                a.GetIsotope(),
                a.GetFormalCharge(),
                str(a.GetChiralTag()),
                a.GetIsAromatic(),
                a.GetNumExplicitHs(),
                a.GetNumRadicalElectrons(),
                a.GetAtomMapNum(),
            ])
        for b in m.GetBonds():
            bonds.append([
                b.GetBeginAtomIdx(),
                b.GetEndAtomIdx(),
                str(b.GetBondType()),
                str(b.GetStereo()),
                list(b.GetStereoAtoms()),
                b.GetIsAromatic(),
                str(b.GetBondDir()),
            ])
        for i in range(m.GetNumAtoms()):
            p = m.GetConformer().GetAtomPosition(i)
            raw = [p.x, p.y, p.z]
            serialized = [struct.unpack("f", struct.pack("f", v))[0] for v in raw]
            maxdelta = max(maxdelta, max(abs(a - b) for a, b in zip(raw, serialized)))
            xyz.append(serialized)
        return {"atoms": atoms, "bonds": bonds, "coordinates_A": xyz}

    if workload == "application1000":
        protocol = read(A / "campaign_protocol.json")
        pockets = read(A / "application_pocket_model.json")
        tasks = read(P / "task_facts.json")
        preparation = read(A / "preparation.json")
        invalid = read(P / "parser_failures.json")
        activities = read(A / "genotype_activity_context.json")
        histories = {}
        for receptor in protocol["receptors"]:
            histories[receptor] = {
                "protocol": protocol,
                "receptor": receptor,
                "seeds": protocol["seeds"],
                "namespace_contract": "one campaign per receptor",
            }
        for folder in sorted((P / "batches").glob("*/*")):
            events = read(folder / "events.json")
            failures = set()
            for error in read(folder / "profile_errors.json"):
                failures.update(error.get("batch_pose_ids", []))
            with (folder / "poses.sdf").open("rb") as stream:
                for mol in Chem.ForwardSDMolSupplier(stream, removeHs=False, sanitize=False):
                    assert mol is not None
                    pid = mol.GetProp("_Name")
                    assert pid not in records
                    known = pid in events and pid not in failures
                    es = sorted(events[pid] or [], key=canon) if known else None
                    records[pid] = {
                        "pose_id": pid,
                        "receptor_id": mol.GetProp("receptor_id"),
                        "ligand_id": mol.GetProp("compound_id"),
                        "engine": "smina",
                        "pose_rank": mol.GetIntProp("pose_rank"),
                        "affinity": mol.GetDoubleProp("affinity"),
                        "pose_metadata": {
                            "profile_state": "measured" if known else "failed",
                            "source_sdf": str(folder / "poses.sdf"),
                            "source_events": str(folder / "events.json"),
                        },
                        "molecule": molecule(mol),
                        "events": es,
                    }
    else:
        C = R / "biological_assay_campaign_v3"
        protocol = read(R / "biological_assay_protocol_v2.json")
        tasks = sorted(read(C / "report.json")["results"], key=lambda t: t["id"])
        pockets = None
        preparation = []
        invalid = []
        activities = read(R / "biological_source_audit_v2/activity_identity_audit.json")
        for a in activities:
            a["compound_id"] = a["molecule_chembl_id"]
        histories = {}
        for task in tasks:
            namespace = task["pdb_id"] + "@seed" + str(task["seed"])
            histories[namespace] = {
                "protocol": protocol,
                "receptor": task["pdb_id"],
                "seed": task["seed"],
                "namespace_contract": "seed in receptor namespace; run_id alone is not a pose key",
            }
            if task["state"] != "evaluated":
                continue
            evaluated = read(C / task["id"] / "evaluated.json")
            lookup = {p["rank"]: p for p in evaluated["poses"] if p["valid"]}
            seen = []
            with ((A.parent / "egfr48" / "poses" / (task["id"] + ".sdf"))).open("rb") as stream:
                for heavy in Chem.ForwardSDMolSupplier(stream, removeHs=True):
                    assert heavy is not None
                    rank = heavy.GetIntProp("rank")
                    seen.append(rank)
                    pose = lookup[rank]
                    pid = task["id"] + "_rank" + str(rank)
                    assert pid not in records
                    known = pose["hinge"] is not None
                    mol = Chem.AddHs(heavy, addCoords=True)
                    records[pid] = {
                        "pose_id": pid,
                        "receptor_id": namespace,
                        "ligand_id": task["compound_id"],
                        "engine": "vina1.2.7-vinardo",
                        "pose_rank": rank,
                        "affinity": pose["score"],
                        "pose_metadata": {
                            "profile_state": "measured" if known else "failed",
                            "source_sdf": str((A.parent / "egfr48" / "poses" / (task["id"] + ".sdf"))),
                            "source_events": str(C / task["id"] / "evaluated.json"),
                        },
                        "molecule": molecule(mol),
                        "events": sorted(pose.get("events", []), key=canon) if known else None,
                    }
            assert set(seen) == set(lookup)
    assert maxdelta < 1e-4
    top = []
    inspect = []
    ranked = collections.defaultdict(list)
    for pid in sorted(records):
        r = records[pid]
        es = r["events"]
        contacts = (
            None
            if es is None
            else sorted(
                set(e["author_residue"] if "author_residue" in e else e["protein_residue"] for e in es)
            )
        )
        if r["pose_rank"] == 1:
            top.append([
                pid,
                r["receptor_id"],
                r["ligand_id"],
                r["affinity"],
                r["pose_metadata"]["profile_state"],
                None if es is None else len(es),
                contacts,
            ])
            if isinstance(r["affinity"], (int, float)) and math.isfinite(r["affinity"]):
                ranked[r["receptor_id"]].append((r["affinity"], pid))
        detail = None
        if pockets is not None:
            definition = pockets["pockets"]["5.0"]
            mp = pockets["mappings"][r["receptor_id"]]
            mapping = mp["mapping"]
            if not definition["usable"] or not mp["eligible_mapping"]:
                detail = {"state": "mapping_or_pocket_unavailable"}
            else:
                missing = sorted(res for res in definition["residues"] if res not in mapping.values())
                if contacts is None:
                    detail = {
                        "state": "profile_unavailable",
                        "outside": None,
                        "unmapped": None,
                        "missing_pocket_residues": missing,
                    }
                else:
                    outside_res = []
                    unknown = []
                    for res in contacts:
                        if res not in mapping:
                            unknown.append(res)
                        elif mapping[res] not in definition["residues"]:
                            outside_res.append(mapping[res])
                    detail = {
                        "state": "measured",
                        "outside": sorted(set(outside_res)),
                        "unmapped": sorted(unknown),
                        "missing_pocket_residues": missing,
                    }
        inspect.append([pid, r["pose_metadata"]["profile_state"], detail])
    selected_ids = sorted(pid for group in ranked.values() for score, pid in sorted(group)[:10])
    selected_compounds = {records[pid]["ligand_id"] for pid in selected_ids}
    answers = {
        "T1": top,
        "T2": {
            "outside_pocket_supported": pockets is not None,
            "poses": inspect,
            "tasks": tasks,
            "preparation": preparation,
            "invalid": invalid,
        },
        "T3": histories,
        "T4": sorted([a for a in activities if a["compound_id"] in selected_compounds], key=canon),
        "T5": [records[pid] for pid in selected_ids],
    }
    for name, result in answers.items():
        write(destination / (name + ".json"), result)
    payloads = {pid: digest(record) for pid, record in records.items()}
    write(destination / "payload_hashes.json", payloads)
    report = {
        "passed": True,
        "workload": workload,
        "poses": len(records),
        "events": sum(len(r["events"] or []) for r in records.values()),
        "profile_states": dict(
            collections.Counter(r["pose_metadata"]["profile_state"] for r in records.values())
        ),
        "task_hashes": {k: digest(v) for k, v in answers.items()},
        "payload_hashes_digest": digest(payloads),
        "max_float32_coordinate_quantization_A": maxdelta,
        "coordinate_contract": (
            "Exact float32 coordinates at the public storage precision; raw coordinate quantization <1e-4 A,"
            " not bitwise equality to original double precision."
        ),
        "shortlist_pose_ids": selected_ids,
        "source": (
            "Raw SDF/event/task/activity/protocol records only; no production query functions or database"
            " exports."
        ),
    }
    write(destination / "report.json", report)
    return report


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
