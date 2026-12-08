from pathlib import Path
import collections
import hashlib
import json
import math
from workload import batches, context, event_residue, mol_payload


def canon(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(x):
    return hashlib.sha256(canon(x).encode()).hexdigest()


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def write(p, x):
    Path(p).write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def read(p):
    return json.loads(Path(p).read_text())


def holdout(cid):
    return int(hashlib.sha256(cid.encode()).hexdigest(), 16) % 10 == 0


def fields(e):
    md = e.get("metadata", {})
    app = "protein_residue" in e
    return dict(
        interaction_type=e["interaction"],
        residue_id=event_residue(e),
        ligand_residue=e.get("ligand_residue"),
        ligand_atom_indices=(e.get("ligand_atom_indices") if app else md.get("indices", {}).get("ligand"))
        or [],
        protein_atom_indices=(e.get("protein_atom_indices") if app else md.get("indices", {}).get("protein"))
        or [],
        ligand_parent_atom_indices=(
            e.get("ligand_parent_indices") if app else md.get("parent_indices", {}).get("ligand")
        )
        or [],
        protein_parent_atom_indices=(
            e.get("protein_parent_indices") if app else md.get("parent_indices", {}).get("protein")
        )
        or [],
        distance=e.get("distance") if app else md.get("distance"),
        angle=e.get("angle") if app else md.get("angle"),
    )


def evidence(r):
    return {
        **{
            k: r[k]
            for k in (
                "pose_id",
                "receptor_id",
                "ligand_id",
                "engine",
                "pose_rank",
                "affinity",
                "pose_metadata",
            )
        },
        "molecule": mol_payload(r["mol"]),
        "events": None if r["events"] is None else sorted(r["events"], key=canon),
    }


def cutoff(ctx):
    return -9 if ctx["pocket"] is not None else 1e308


def qualify(r, ctx):
    return (
        r["pose_rank"] == 1
        and r["affinity"] is not None
        and math.isfinite(r["affinity"])
        and r["affinity"] <= cutoff(ctx)
    )


def rules(ctx):
    # Frozen author-residue hinge definition from original campaign. Assay legacy 1M17 uses MET769.
    return {
        rid: {
            "residue_id": "MET769.A" if rid.split("@")[0] == "1M17" else "MET793.A",
            "interaction_type": ["HBDonor", "HBAcceptor"],
        }
        for rid in sorted(ctx["histories"])
    }


def request(ctx, bound=None):
    rr = rules(ctx)
    if bound is not None:
        rr = {k: {**v, "distance_max": bound} for k, v in rr.items()}
    return dict(
        contacts_by_receptor=rr, affinity_threshold=-9 if ctx["pocket"] is not None else None, top_rank=1
    )


def oracle_selection(rows, ctx, bound=None):
    result = []
    rr = rules(ctx)
    for r in rows:
        if not qualify(r, ctx):
            continue
        selected = []
        unknown = 0
        for e in r["events"] or []:
            f = fields(e)
            rule = rr[r["receptor_id"]]
            if f["residue_id"] == rule["residue_id"] and f["interaction_type"] in rule["interaction_type"]:
                if bound is None or f["distance"] is not None and f["distance"] <= bound:
                    selected.append(e)
                if bound is not None and f["distance"] is None:
                    unknown += 1
        complete = r["events"] is not None
        result.append(
            dict(
                pose_id=r["pose_id"],
                receptor_id=r["receptor_id"],
                ligand_id=r["ligand_id"],
                affinity=r["affinity"],
                contact_state=(
                    "present" if selected else ("absent" if complete and not unknown else "unknown")
                ),
                matching_events=len(selected),
                unresolved_geometry_events=unknown,
                stored_events=len(r["events"] or []),
                evidence_complete=complete,
            )
        )
    return sorted(result, key=lambda r: r["pose_id"])


def comparison(selection, ctx):
    groups = collections.defaultdict(lambda: collections.defaultdict(set))
    for r in selection:
        groups[r["ligand_id"]][r["receptor_id"]].add(r["contact_state"])
    return [
        [
            cid,
            [
                [
                    rec,
                    (
                        "present"
                        if "present" in rs[rec]
                        else "absent" if rs[rec] == {"absent"} else "unknown" if rs[rec] else "not_selected"
                    ),
                ]
                for rec in rules(ctx)
            ],
        ]
        for cid, rs in sorted(groups.items())
    ]


def make_oracle(workload, out):
    ctx = context(workload)
    small = []
    all_hashes = {}
    counts = collections.Counter()
    native_contacts = {}
    phases = {}
    for bb in batches(workload):
        for r in bb:
            pid = r["pose_id"]
            all_hashes[pid] = digest(evidence(r))
            counts["poses"] += 1
            counts["events"] += len(r["events"] or [])
            counts["append_poses" if holdout(r["ligand_id"]) else "initial_poses"] += 1
            # Native contact projection digest per pose, independent of adapter/native write.
            native_contacts[pid] = digest(
                sorted({
                    event_residue(e).strip().lower() + "." + e["interaction"].strip().lower()
                    for e in r["events"] or []
                })
            )
            if qualify(r, ctx):
                small.append(r)
    for phase in ["initial", "full"]:
        rows = [r for r in small if phase == "full" or not holdout(r["ligand_id"])]
        basic = oracle_selection(rows, ctx)
        geom = oracle_selection(rows, ctx, 3.5)
        detail = []
        rr = rules(ctx)
        for r in rows:
            for e in r["events"] or []:
                f = fields(e)
                rule = rr[r["receptor_id"]]
                if (
                    f["residue_id"] == rule["residue_id"]
                    and f["interaction_type"] in rule["interaction_type"]
                    and f["distance"] is not None
                    and f["distance"] <= 3.5
                ):
                    detail.append([r["pose_id"], e])
        tasks = dict(
            missing=[r for r in basic if r["contact_state"] == "absent"],
            geometry={"selection": geom, "events": sorted(detail, key=canon)},
            compare=comparison(basic, ctx),
            export=sorted((evidence(r) for r in rows), key=lambda r: r["pose_id"]),
            changed_rule=oracle_selection(rows, ctx, 3.0),
        )
        phases[phase] = {k: digest(v) for k, v in tasks.items()}
        write(
            out / (workload + "_" + phase + "_counts.json"),
            {
                "selected": len(rows),
                "missing": len(tasks["missing"]),
                "geometry_events": len(detail),
                "changed_rule_states": dict(
                    collections.Counter(r["contact_state"] for r in tasks["changed_rule"])
                ),
            },
        )
    write(
        out / (workload + "_oracle.json"),
        dict(ctx=ctx, counts=dict(counts), hashes=all_hashes, native_contacts=native_contacts, tasks=phases),
    )
