"""End-to-end storage, narrow SQL and reproducible investigation contracts."""

import base64
import hashlib
import json
import sqlite3
from unittest.mock import patch

import pandas as pd
import pytest
from rdkit import Chem

from prodock.core import ProDockPipeline
from prodock.database import PoseDatabase, PoseQuery
from prodock.postprocess.interaction.models import PoseInteractionTableResult
from prodock.postprocess.interaction.persistence import prepare_interaction_storage


def make_result():
    mol = Chem.MolFromSmiles("CCO")
    mol.SetProp("custom", "retained")
    for _ in range(2):
        mol.AddConformer(Chem.Conformer(3), assignId=True)
    frame = pd.DataFrame(
        [
            dict(
                pose_id=f"p{i}",
                receptor_id="R1" if i < 5 else "R2",
                ligand_id=f"L{i % 5}",
                engine="vina",
                pose_rank=1,
                affinity=-8.0,
                mol=mol,
                pose_metadata={"user_note": "keep"},
            )
            for i in range(6)
        ]
    )
    event = dict(
        indices={"ligand": [0, 1], "protein": [23]},
        parent_indices={"ligand": [3, 4], "protein": [123]},
        distance=2.9,
        angle=155.0,
        ligand_residue="LIG1",
        metadata={"custom": "geometry"},
    )
    detail = {"HBDonor": {"MET10.A": [event, {**event, "distance": 3.1}]}}
    summary = pd.DataFrame(
        [
            {
                "pose_id": f"p{i}",
                "interaction_detail": detail if i in (0, 5) else None,
                "interaction_compact": {"HBDonor": ["MET10.A"]} if i in (0, 5) else None,
            }
            for i in range(4)
        ]
        + [{"pose_id": "p5", "interaction_detail": detail, "interaction_compact": {"HBDonor": ["MET10.A"]}}]
    )
    return PoseInteractionTableResult(
        merged_df=frame,
        summary_df=summary,
        errors=[{"batch_pose_ids": ["p2"], "error_type": "ValueError", "message": "bad input"}],
        settings={"test": True},
    )


@pytest.fixture
def stored(tmp_path):
    result = make_result()
    frame, payload, settings = prepare_interaction_storage(result.merged_df, result, enabled=True)
    pipeline = ProDockPipeline(tmp_path, progress=False, log_colored=False)
    path = pipeline.save_database(df=frame, interactions_by_pose=payload, analysis_settings=settings)
    with PoseDatabase(path) as db:
        # One legacy row without an explicit completion annotation.
        db.connection.execute("UPDATE poses SET metadata_json='{}' WHERE pose_id='p3'")
        db.connection.commit()
    return path


def test_normal_run_persists_details_and_status(tmp_path):
    result = make_result()
    pipeline = ProDockPipeline(tmp_path, progress=False, log_colored=False)
    campaign_path = tmp_path / "campaign.json"
    campaign_path.write_text("{}")
    with (
        patch.object(pipeline, "prepare_receptors", return_value=[]),
        patch.object(pipeline, "prepare_ligands", return_value=tmp_path),
        patch.object(pipeline, "build_campaign", return_value={}),
        patch.object(pipeline, "save_campaign", return_value=campaign_path),
        patch("prodock.core.BatchConfig.from_file"),
        patch("prodock.core.BatchDock.run_from_config", return_value=[]),
        patch.object(pipeline, "crawl_poses", return_value=result.merged_df) as crawl,
        patch.object(pipeline, "extract_interactions", return_value=(result, {})),
    ):
        output = pipeline.run(ligand_dir=tmp_path, extract_interaction=True)
        crawl.assert_called_once_with(backend="auto")
    with PoseQuery(output.db_path) as q:
        events = q.interactions(pose_id="p0")
        assert len(events) == 2
        assert [e.occurrence_index for e in events] == [0, 1]
        assert events[0].ligand_atom_indices == [0, 1]
        assert events[0].protein_parent_atom_indices == [123]
        assert [e.distance for e in events] == [2.9, 3.1]
        assert events[0].angle == 155.0
        assert events[0].metadata["custom"] == "geometry"
        states = {p.pose_id: p.pose_metadata["interaction_analysis"]["status"] for p in q.poses()}
        assert states == dict(p0="complete", p1="empty", p2="failed", p3="empty", p4="unknown", p5="complete")
        assert all(p.pose_metadata["user_note"] == "keep" for p in q.poses())
        assert q.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert not q.connection.execute("PRAGMA foreign_key_check").fetchall()
        settings = json.loads(q.connection.execute("SELECT config_json FROM runs").fetchone()[0])
        assert settings["interaction_analysis"]["settings"]["events_requested"] is True


@pytest.mark.parametrize("enabled", [False, True])
def test_missingness_and_empty_replacement(stored, enabled):
    result = make_result()
    result.summary_df["interaction_detail"] = None
    frame, payload, _ = prepare_interaction_storage(result.merged_df, result, enabled=enabled)
    with PoseDatabase(stored) as db:
        db.insert_dataframe(frame, interactions_by_pose=payload)
    with PoseQuery(stored) as q:
        pose = q.pose(pose_id="p0", include_mol=False)
        assert pose.pose_metadata["interaction_analysis"]["status"] == ("empty" if enabled else "not_run")
        assert len(q.interactions(pose_id="p0")) == (0 if enabled else 2)


@pytest.mark.parametrize("kind", ["database", "query"])
def test_narrow_projections_and_geometry(stored, kind):
    with PoseDatabase(stored) as db:
        # NULL residue occurrences must not be collapsed in count fingerprints.
        for i in range(2):
            db.add_interaction(pose_id="p3", interaction_type="Other", occurrence_index=i)
        q = PoseQuery(connection=db.connection) if kind == "query" else db
        summary = q.interaction_summary if kind == "query" else q.get_interaction_summary
        fingerprint = q.fingerprint if kind == "query" else q.interaction_fingerprint
        interactions = q.interactions if kind == "query" else q.query_interactions
        expected = summary()
        expected_fp = fingerprint(mode="count")

        def deny_wide(action, table, column, database, trigger):
            if action == sqlite3.SQLITE_READ and (
                (table == "interactions" and (column.endswith("_json") or column in {"angle", "distance"}))
                or (table == "poses" and column == "mol_blob")
            ):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        q.connection.set_authorizer(deny_wide)
        try:
            assert summary() == expected
            pd.testing.assert_frame_equal(fingerprint(mode="count"), expected_fp)
            assert "Other" in expected["p3"]
            assert expected_fp.loc["p3"].sum() == 2
        finally:
            q.connection.set_authorizer(None)
        assert len(interactions(distance_max=3.0, angle_min=150)) == 2
        assert summary(distance_max=3.0) == {"p0": {"HBDonor": ["MET10.A"]}, "p5": {"HBDonor": ["MET10.A"]}}
        assert fingerprint(mode="count", distance_max=3.0).loc["p0"].sum() == 1
        for bounds in ({"distance_max": float("nan")}, {"angle_min": 170, "angle_max": 120}):
            with pytest.raises(ValueError):
                interactions(**bounds)


RULES = {
    "R1": {"residue_id": "MET10.A", "interaction_type": "HBDonor", "distance_max": 3.0},
    "R2": {"residue_id": "MET10.A", "interaction_type": "HBDonor", "distance_max": 3.0},
}


def test_investigation_and_comparison(stored):
    with PoseQuery(stored) as q:
        rows = q.investigate_contacts(contacts_by_receptor=RULES, affinity_threshold=-7).set_index("pose_id")
        assert rows.contact_state.to_dict() == dict(
            p0="present", p1="absent", p2="unknown", p3="unknown", p4="unknown", p5="present"
        )
        assert rows.loc["p0", "matching_events"] == 1
        assert rows.loc["p0", "stored_events"] == 2
        assert q.investigate_contacts(contacts_by_receptor=RULES, affinity_threshold=-10).empty
        comparison = q.compare_contacts(contacts_by_receptor=RULES)
        assert comparison.loc["L0"].to_dict() == {"R1": "present", "R2": "present"}
        assert comparison.loc["L1"].to_dict() == {"R1": "absent", "R2": "not_selected"}
        absent = q.investigate_contacts(contacts_by_receptor=RULES, contact_state="absent")
        assert absent.pose_id.tolist() == ["p1"]


def test_lossless_export_and_atomic_failure(stored, tmp_path):
    with PoseQuery(stored) as q:
        output = q.export_investigation(tmp_path / "evidence", contacts_by_receptor=RULES, contact_state="present")
        manifest = json.loads((output / "manifest.json").read_text())
        assert (manifest["pose_count"], manifest["event_count"]) == (2, 4)
        for name, record in manifest["files"].items():
            assert hashlib.sha256((output / name).read_bytes()).hexdigest() == record["sha256"]
        for line in (output / "poses.jsonl").read_text().splitlines():
            row = json.loads(line)
            raw = q.connection.execute("SELECT * FROM poses WHERE pose_db_id=?", (row["pose_db_id"],)).fetchone()
            assert base64.b64decode(row["mol_blob"]) == raw["mol_blob"]
            assert row["metadata_json"] == raw["metadata_json"]
        events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
        assert events == [
            dict(row)
            for row in q.connection.execute("SELECT * FROM interactions ORDER BY pose_db_id, interaction_id")
        ]
        with pytest.raises(FileExistsError):
            q.export_investigation(output, contacts_by_receptor=RULES)
        with patch("prodock.database.investigation.deserialize_mol", side_effect=KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt):
                q.export_investigation(tmp_path / "failed", contacts_by_receptor=RULES)
        assert not (tmp_path / "failed").exists()
        assert not list(tmp_path.glob(".prodock-evidence-*"))
        assert not q.connection.in_transaction


def test_reads_preserve_caller_transaction(stored, tmp_path):
    with PoseDatabase(stored) as db:
        db.connection.execute("BEGIN")
        db.connection.execute("UPDATE pose_scores SET affinity=-99 WHERE pose_db_id=1")
        with PoseQuery(connection=db.connection) as q:
            q.export_investigation(tmp_path / "uncommitted", contacts_by_receptor=RULES)
        assert db.connection.in_transaction
        db.connection.rollback()
        assert db.get_pose(pose_db_id=1).affinity == -8


def test_missing_geometry_is_unknown(stored):
    with PoseDatabase(stored) as db:
        db.connection.execute("UPDATE interactions SET distance=NULL WHERE pose_db_id=1")
        db.connection.commit()
        with PoseQuery(connection=db.connection) as q:
            rows = q.investigate_contacts(contacts_by_receptor=RULES).set_index("pose_id")
            assert rows.loc["p0", "contact_state"] == "unknown"
            assert rows.loc["p0", "unresolved_geometry_events"] == 2
            presence_only = {"R1": {"residue_id": "MET10.A", "interaction_type": "HBDonor"}}
            assert q.investigate_contacts(contacts_by_receptor=presence_only).iloc[0].contact_state == "present"


def test_failed_replacement_clears_previous_events(stored):
    result = make_result()
    result.errors.append({"batch_pose_ids": ["p0"], "message": "new attempt failed"})
    frame, payload, _ = prepare_interaction_storage(result.merged_df, result, enabled=True)
    with PoseDatabase(stored) as db:
        db.insert_dataframe(frame, interactions_by_pose=payload)
        assert db.query_interactions(pose_id="p0") == []
    with PoseQuery(stored) as q:
        assert q.investigate_contacts(contacts_by_receptor=RULES).iloc[0].contact_state == "unknown"


def test_merged_evidence_not_mislabelled_complete(stored):
    result = make_result()
    frame, payload, _ = prepare_interaction_storage(
        result.merged_df, result, enabled=True, replace_interactions=False
    )
    with PoseDatabase(stored) as db:
        db.insert_dataframe(frame, interactions_by_pose=payload, replace_interactions=False)
    with PoseQuery(stored) as q:
        rows = q.investigate_contacts(contacts_by_receptor=RULES)
        assert set(rows.contact_state) == {"unknown"}


def test_export_uses_one_snapshot(stored, tmp_path):
    from prodock.database import investigation

    original = investigation.investigate_contacts

    def select_then_change(query, **request):
        selection = original(query, **request)
        with sqlite3.connect(stored) as other:
            other.execute("UPDATE interactions SET distance=99")
        return selection

    with PoseQuery(stored) as q, patch.object(investigation, "investigate_contacts", select_then_change):
        output = q.export_investigation(tmp_path / "snapshot", contacts_by_receptor=RULES, contact_state="present")
    events = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
    assert len(events) == 4
    assert {e["distance"] for e in events} == {2.9, 3.1}
