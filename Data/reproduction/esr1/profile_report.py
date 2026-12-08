"""Common complete-pose contact report, including every original parent."""

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from types import SimpleNamespace
from native_runner import write
from molecular_gate import expected_states


def main():
    p = argparse.ArgumentParser()
    p.add_argument("spec", type=Path)
    p.add_argument("native", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--preparation-check", type=Path, required=True)
    a = p.parse_args()
    spec = json.loads(a.spec.read_text())
    out = a.out.resolve()
    out.mkdir(exist_ok=False)
    from rdkit import Chem
    import numpy as np
    import pandas as pd
    from prodock.core import ProDockPipeline
    from prodock.postprocess.interaction.persistence import prepare_interaction_storage
    from prodock.postprocess.interaction.contact_comparison import compare_detected_contacts

    started = time.time_ns()
    reference = json.loads(Path(spec["reference_contacts"]).read_text())
    assert reference["analysis"]["status"] in ("complete", "empty")
    ledger = json.loads((a.native / "ledger.json").read_text())
    preparation = json.loads(a.preparation_check.read_text())
    assert preparation["status"] == "completed" and preparation["arm"] == spec["arm"]
    assert preparation["spec_sha256"] == hashlib.sha256(a.spec.read_bytes()).hexdigest()
    assert preparation["ledger_sha256"] == hashlib.sha256((a.native / "ledger.json").read_bytes()).hexdigest()
    assert preparation["input_sha256"] == spec["input_sha256"]
    preparation_sha = hashlib.sha256(a.preparation_check.read_bytes()).hexdigest()
    identities = expected_states(spec, a.native, ledger)
    assert set(preparation["states"]) == set(identities)
    write(
        out / "molecular_expected_states.json",
        {
            "native_ledger_sha256": hashlib.sha256((a.native / "ledger.json").read_bytes()).hexdigest(),
            "preparation_check_path": str(a.preparation_check),
            "preparation_check_sha256": preparation_sha,
            "arm": spec["arm"],
            "source_policy": (
                "Actual native prepared states; existing explicit ProDock sulfoxide input transport; no"
                " output repair"
            ),
            "states": {
                state: {"expected_structure_sha256": value.sha256} for state, value in identities.items()
            },
        },
    )
    parents = {
        r["parent_id"]: {
            "parent_id": r["parent_id"],
            "native_prepared": r["prepared"],
            "native_poses": r["poses"],
            "score": None,
            "selected_pose_id": None,
            "profile_status": "not_run",
            "reference_recall": None,
            "profiled_poses": 0,
            "failed_profiles": 0,
            "molecular_status": "not_run",
            "molecular_verified_poses": 0,
            "molecular_invalid_poses": 0,
            "molecular_rejected_rank1_states": {},
        }
        for r in ledger
    }
    assert len(parents) == spec["n"]
    for sid, record in preparation["states"].items():
        assert record["parent_id"] in parents and record["status"] in ("verified", "invalid")
        parent = parents[record["parent_id"]]
        parent.setdefault("preparation_state_eligibility", {})[sid] = {
            k: record[k] for k in ("status", "reason", "scope")
        }
        if record["status"] == "invalid" and not parent["native_poses"]:
            parent.update(
                profile_status="failed",
                molecular_status="preparation_identity_unverified",
                molecular_failure_reason="Declared prepared-state identity not verified",
            )
    # A raw affinity without a verifiable molecular pose remains provenance,
    # not an eligible parent score. A verified molecule with a failed contact
    # calculation can still supply its score, with unknown contacts.
    if spec["arm"] == "easydock":
        for record in ledger:
            if any(s["raw_pose_count"] for s in record["states"]) and not record["poses"]:
                parents[record["parent_id"]].update(
                    profile_status="failed",
                    molecular_status="unverifiable",
                    molecular_failure_reason="native_pose_conversion_failed",
                )
    pipeline = ProDockPipeline(out / "project", engines=["gnina"], cpu=1, progress=False, log_colored=False)
    db = sqlite3.connect(out / "contacts.sqlite")
    db.executescript(
        "CREATE TABLE poses(pose_id TEXT PRIMARY KEY,parent_id TEXT,state_id TEXT,rank INTEGER,score"
        " REAL,profile_status TEXT,comparison_json TEXT,events_json TEXT,identity_status TEXT NOT"
        " NULL,identity_json TEXT NOT NULL); CREATE TABLE parents(parent_id TEXT PRIMARY KEY,record_json"
        " TEXT);"
    )
    batch = []
    seen = set()
    counts = {
        "poses": 0,
        "profile_failed": 0,
        "hydrogens_added": 0,
        "molecular_verified": 0,
        "molecular_invalid": 0,
    }
    first = None
    settings = None

    def flush():
        nonlocal first, settings
        if not batch:
            return
        frame = pd.DataFrame([r["row"] for r in batch if r["error"] is None])
        results = {}
        details = {}
        if not frame.empty:
            result, _ = pipeline.extract_interactions(
                poses=frame,
                receptor_specs=[SimpleNamespace(receptor_id="5UFX_A")],
                interaction_receptor_pdb_by_id={"5UFX_A": spec["profiling_receptor"]},
                interaction_ultra_safe=False,
                batch_size=100,
                n_jobs=spec["cores"],
                fail_fast=False,
                pose_id_col="pose_id",
            )
            stored, details, settings = prepare_interaction_storage(result.merged_df, result, enabled=True)
            assert set(stored.pose_id) == set(
                frame.pose_id
            ), "Profiler changed or dropped supplied pose identities"
            results = {r.pose_id: r for r in stored.itertuples(index=False)}
        with (out / "pose_contacts.jsonl").open("a") as events:
            for record in batch:
                item = record["item"]
                pose_id = item["pose_id"]
                parent = parents[item["parent_id"]]
                row = results.get(pose_id)
                analysis = (
                    row.pose_metadata["interaction_analysis"]
                    if row is not None
                    else {"status": "failed", "error": record["error"] or "missing profile result"}
                )
                status = analysis["status"]
                detail = details.get(pose_id)
                identity = record["identity"]
                valid = identity["status"] == "verified"
                assert valid or (status == "failed" and detail is None)
                comparison = compare_detected_contacts(
                    reference["events"],
                    detail,
                    reference_status=reference["analysis"]["status"],
                    candidate_status=status,
                )
                report = {
                    **item,
                    "analysis": analysis,
                    "comparison": comparison,
                    "events": detail,
                    "ligand_hydrogens_added": record["added_h"],
                    "molecular_identity": identity,
                }
                events.write(json.dumps(report, allow_nan=False, default=str) + "\n")
                db.execute(
                    "INSERT INTO poses VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (
                        pose_id,
                        item["parent_id"],
                        item["state_id"],
                        item["rank"],
                        item["score"],
                        status,
                        json.dumps(comparison),
                        json.dumps(detail, default=str),
                        identity["status"],
                        json.dumps(identity),
                    ),
                )
                counts["poses"] += 1
                counts["molecular_verified" if valid else "molecular_invalid"] += 1
                parent["molecular_verified_poses" if valid else "molecular_invalid_poses"] += 1
                good = status in ("complete", "empty")
                parent["profiled_poses"] += int(good)
                parent["failed_profiles"] += int(not good)
                counts["profile_failed"] += int(not good)
                if item["rank"] == 1 and not valid:
                    parent["molecular_rejected_rank1_states"][item["state_id"]] = identity["reason"]
                if item["rank"] == 1 and valid:
                    key = (item["score"], item["state_id"])
                    if parent["score"] is None or key <= (parent["score"], parent["selected_state_id"]):
                        parent.update(
                            score=item["score"],
                            selected_pose_id=pose_id,
                            selected_state_id=item["state_id"],
                            profile_status=status,
                            molecular_status="verified",
                            reference_recall=comparison["reference_recall"],
                            shared_contacts=len(comparison["shared"]) if good else None,
                            absent_reference_contacts=len(comparison["absent_reference"]) if good else None,
                            additional_contacts=len(comparison["additional_candidate"]) if good else None,
                        )
                if first is None and good:
                    first = time.time_ns()
        db.commit()
        batch.clear()
        write(out / "progress.json", {**counts, "updated_ns": time.time_ns()})

    supplier = (
        Chem.SDMolSupplier(str(a.native / "poses.sdf"), removeHs=False)
        if (a.native / "poses.sdf").stat().st_size
        else []
    )
    with (a.native / "poses.jsonl").open() as metadata:
        for mol, line in zip(supplier, metadata, strict=True):
            item = json.loads(line)
            assert item["parent_id"] in parents and item["pose_id"] not in seen
            seen.add(item["pose_id"])
            error = None
            added = 0
            profile_mol = None
            assert item["state_id"] in identities, "Returned pose lacks expected prepared-state provenance"
            assert mol is None or mol.GetProp("_Name") == item["pose_id"], "Pose identity mismatch"
            identity = identities[item["state_id"]].check(mol)
            prepared = preparation["states"][item["state_id"]]
            assert prepared["parent_id"] == item["parent_id"]
            identity["preparation_identity"] = {k: prepared[k] for k in ("status", "reason", "scope")}
            if prepared["status"] != "verified":
                identity["native_pose_identity"] = {k: identity[k] for k in ("status", "reason")}
                identity.update(status="invalid", reason="prepared_state_identity_unverified")
            if identity["status"] != "verified":
                error = "MolecularIdentityFailure: " + identity["reason"]
            else:
                try:
                    before = mol.GetConformer().GetPositions().copy()
                    profile_mol = Chem.AddHs(mol, addCoords=True)
                    assert np.array_equal(profile_mol.GetConformer().GetPositions()[: len(before)], before)
                    added = profile_mol.GetNumAtoms() - mol.GetNumAtoms()
                    counts["hydrogens_added"] += added
                except Exception as exc:
                    error = repr(exc)
            batch.append({
                "item": item,
                "identity": identity,
                "error": error,
                "added_h": added,
                "row": {
                    "pose_id": item["pose_id"],
                    "receptor_id": "5UFX_A",
                    "ligand_id": item["parent_id"],
                    "engine": spec["arm"],
                    "pose_rank": item["rank"],
                    "affinity": item["score"],
                    "mol": profile_mol,
                },
            })
            if len(batch) >= 1000:
                flush()
    flush()
    for parent in parents.values():
        if parent["score"] is None and parent["native_poses"]:
            parent.update(
                profile_status="failed",
                molecular_status="no_eligible_rank1",
                molecular_failure_reason="No molecularly verified native rank1 pose",
            )
        db.execute("INSERT INTO parents VALUES(?,?)", (parent["parent_id"], json.dumps(parent)))
    db.commit()
    db.close()
    with sqlite3.connect(f"file:{out}/contacts.sqlite?mode=ro", uri=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM poses").fetchone()[0] == counts["poses"]
        assert conn.execute("SELECT COUNT(*) FROM parents").fetchone()[0] == len(parents)
        # Normal real-world reopen/query: top scores and their full interactions.
        reopened = conn.execute(
            "SELECT pose_id,events_json FROM poses WHERE rank=1 AND identity_status='verified' ORDER BY"
            " score,pose_id LIMIT 20"
        ).fetchall()
    write(out / "parents.json", list(parents.values()))
    write(
        out / "profile_settings.json",
        {
            "native_profile_settings": settings if settings is not None else reference["settings"],
            "definition_source": (
                "executed_candidate_profiler"
                if settings is not None
                else "qualified_reference_no_candidate_profile_executed"
            ),
            "molecular_identity_policy": (
                "Common explicit-H graph-isomorphism and specified-3D-stereo gate; invalid/unverifiable poses"
                " never supply a ranking score or contacts; raw outputs retained"
            ),
            "ligand_hydrogen_policy": (
                "RDKit AddHs(addCoords=True); preserve all existing atoms and coordinates; add only missing"
                " hydrogens; no protonation optimization"
            ),
            "reference_contacts": spec["reference_contacts"],
            "water_mediated_contacts": False,
        },
    )
    write(
        out / "report.json",
        {
            "status": "completed",
            "start_ns": started,
            "end_ns": time.time_ns(),
            "first_profile_ns": first,
            "requested_parents": len(parents),
            "scored_parents": sum(r["score"] is not None for r in parents.values()),
            "rank1_profiled_parents": sum(
                r["profile_status"] in ("complete", "empty") for r in parents.values()
            ),
            "native_poses_expected": sum(r["poses"] for r in ledger),
            **counts,
            "reopened_query_rows": len(reopened),
        },
    )
    assert counts["poses"] == sum(r["poses"] for r in ledger)


if __name__ == "__main__":
    main()
