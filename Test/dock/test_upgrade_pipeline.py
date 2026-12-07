"""The public pipeline retains preparation decisions through campaign and storage."""

import json
import sqlite3
from unittest.mock import patch

import pandas as pd
import pytest
from rdkit import Chem
from prodock.core import ProDockPipeline, PreparedReceptorSpec


def pipeline(tmp_path, **kw):
    return ProDockPipeline(tmp_path, engines=["vina", "qvina"], progress=False, log_colored=False, **kw)


def test_pipeline_filters_only_explicit_unusable_inputs(tmp_path):
    p = pipeline(tmp_path)
    d = tmp_path / "ligands"
    d.mkdir()
    for name in ["ready", "unsupported", "unassessed"]:
        (d / (name + ".pdbqt")).write_text("fixture")
    rec = tmp_path / "receptor.pdbqt"
    rec.write_text("fixture")
    rows = [{"out_path": str(d / (n + ".pdbqt")), "status": n} for n in ["ready", "unsupported", "unassessed"]]
    p._ligand_preparation_selection = {engine: {"records": rows} for engine in p.engines}
    campaign = p.build_campaign(
        receptor_specs=[PreparedReceptorSpec("R", rec, (0, 0, 0), (20, 20, 20))], ligand_dir=d
    )
    for sw in campaign.receptors[0].softwares:
        assert {x.id for x in sw.ligands} == {"ready", "unassessed"}
    assert (d / "unsupported.pdbqt").read_text() == "fixture"


def test_pipeline_preparation_failure_and_lineage_are_persisted(tmp_path):
    p = pipeline(tmp_path, ligand_workers=1)
    d = p.prepare_ligands(
        ligands=[{"id": "ethanol", "smiles": "CCO"}, {"id": "invalid", "smiles": "invalid_smiles"}]
    )
    records = json.loads((d / "preparation_manifest.json").read_text())
    assert len(records) == 2 and [x["status"] for x in records] == ["ok", "failed"]
    assert records[0]["lineage"]["source_id"]
    assert records[0]["preparation"]["publication"]["completion_required"] is True
    assert records[0]["output_publication"]["sha256"]
    assert records[1]["failure_class"] == "chemical_rejection"
    assert records[1]["failure_diagnosis"]["reason_code"] == "invalid_input_graph"
    selected = json.loads((d / "engine_readiness.json").read_text())
    assert selected["vina"]["requested"] == 2
    assert selected["vina"]["counts"]["ready"] == 1 and selected["vina"]["counts"]["failed"] == 1
    frame = pd.DataFrame(
        [
            {
                "receptor_id": "R",
                "ligand_id": "ethanol",
                "engine": "vina",
                "pose_rank": 1,
                "affinity": -5.0,
                "mol": Chem.MolFromSmiles("CCO"),
            }
        ]
    )
    with patch("prodock.core.PoseCrawler") as crawler:
        crawler.return_value.crawl_mols.return_value = frame
        df = p.crawl_poses()
    link = df.iloc[0].pose_metadata["ligand_preparation"]
    assert link["lineage"]["state_id"] == records[0]["lineage"]["state_id"]
    assert records[link["record_number"]]["lineage"]["source_id"] == link["lineage"]["source_id"]
    import hashlib

    assert link["manifest_sha256"] == hashlib.sha256((d / "preparation_manifest.json").read_bytes()).hexdigest()
    assert "diagnostics" not in link  # Complete record stored once in run provenance.
    db = p.save_database(df=df)
    with sqlite3.connect(db) as connection:
        config = json.loads(connection.execute("SELECT config_json FROM runs").fetchone()[0])
        assert config["ligand_preparation"]["records"][1]["status"] == "failed"
        assert (
            config["ligand_preparation"]["records"][0]["preparation"]["publication"]
            == records[0]["preparation"]["publication"]
        )
        assert config["ligand_preparation"]["records"][1]["failure_diagnosis"] == records[1]["failure_diagnosis"]
        stored = json.loads(connection.execute("SELECT metadata_json FROM poses").fetchone()[0])
        assert stored["ligand_preparation"]["lineage"]["source_id"] == records[0]["lineage"]["source_id"]


def test_new_settings_do_not_enable_states_by_default(tmp_path):
    p = pipeline(tmp_path)
    assert p.ligand_states is None and p.ligand_workers == 1 and p.docking_execution == {}
    assert p.ligand_publication_policy == "auto"


def test_reused_pipeline_does_not_filter_external_library_by_previous_readiness(tmp_path):
    p = pipeline(tmp_path)
    p._ligand_preparation_selection = {"vina": {"records": []}}
    p._ligand_lineage_by_file = {"external": {"lineage": {"source_id": "old"}}}
    p._ligand_preparation_records = [{"source": "old"}]
    p._preparation_manifest_bytes = b'[{"source":"old"}]'
    p._preparation_context_bytes = b'{"workers":8}'
    library = tmp_path / "external_library"
    library.mkdir()
    (library / "external.pdbqt").write_text("fixture")
    rec = tmp_path / "receptor.pdbqt"
    rec.write_text("fixture")
    path = p.prepare_ligands(ligand_dir=library)
    campaign = p.build_campaign(
        receptor_specs=[PreparedReceptorSpec("R", rec, (0, 0, 0), (20, 20, 20))], ligand_dir=path
    )
    assert all([x.id for x in sw.ligands] == ["external"] for sw in campaign.receptors[0].softwares)
    assert p._ligand_lineage_by_file == {} and p._ligand_preparation_records == []
    assert p._preparation_manifest_bytes is None
    assert p._preparation_context_bytes is None


def test_preparation_provenance_uses_execution_snapshot_if_manifest_is_edited(tmp_path):
    p = pipeline(tmp_path)
    d = p.prepare_ligands(ligands=[{"id": "ethanol", "smiles": "CCO"}])
    original = (d / "preparation_manifest.json").read_bytes()
    (d / "preparation_manifest.json").write_text("[]")
    df = pd.DataFrame(
        [
            {
                "receptor_id": "R",
                "ligand_id": "ethanol",
                "engine": "vina",
                "pose_rank": 1,
                "affinity": -5.0,
                "mol": Chem.MolFromSmiles("CCO"),
            }
        ]
    )
    db = p.save_database(df=df)
    with sqlite3.connect(db) as connection:
        config = json.loads(connection.execute("SELECT config_json FROM runs").fetchone()[0])
    import hashlib

    assert config["ligand_preparation"]["manifest_sha256"] == hashlib.sha256(original).hexdigest()
    assert config["ligand_preparation"]["records"] == json.loads(original)


def test_preparation_settings_are_frozen_before_later_pipeline_changes(tmp_path):
    p = pipeline(tmp_path, ligand_workers=1)
    d = p.prepare_ligands(ligands=[{"id": "ethanol", "smiles": "CCO"}])
    actual_selection = json.loads((d / "engine_readiness.json").read_text())
    original_seed = p.seed
    p.ligand_workers = 4
    p.ligand_states = {"policy": "dimorphite", "ph_min": 7.4, "ph_max": 7.4}
    p.seed = 17 if original_seed != 17 else 42
    p.ligand_publication_policy = "strict"
    p._ligand_preparation_selection["vina"]["counts"]["ready"] = 999
    frame = pd.DataFrame(
        [
            {
                "receptor_id": "R",
                "ligand_id": "ethanol",
                "engine": "vina",
                "pose_rank": 1,
                "affinity": -5.0,
                "mol": Chem.MolFromSmiles("CCO"),
            }
        ]
    )
    db = p.save_database(df=frame)
    with sqlite3.connect(db) as connection:
        config = json.loads(connection.execute("SELECT config_json FROM runs").fetchone()[0])
    preparation = config["ligand_preparation"]
    assert preparation["workers"] == 1
    assert preparation["states"] == {"policy": "input"}
    assert preparation["seed"] == original_seed
    assert preparation["publication_policy"] == "auto"
    assert preparation["engine_selection"] == actual_selection


def test_public_pipeline_strict_publication_does_not_silently_fallback(tmp_path, monkeypatch):
    import errno
    from prodock import reuse

    def unsupported(*args, **kwargs):
        raise OSError(errno.EINVAL, "controlled unavailable exclusive rename")

    monkeypatch.setattr(reuse, "publish_directory", unsupported)
    strict = pipeline(tmp_path / "strict", ligand_publication_policy="strict")
    folder = strict.prepare_ligands(ligands=[{"id": "ethanol", "smiles": "CCO"}])
    rows = json.loads((folder / "preparation_manifest.json").read_text())
    assert rows[0]["status"] == "failed" and rows[0]["failure_class"] == "infrastructure_or_unclassified"
    assert not list(folder.glob("*.pdbqt"))
    compatible = pipeline(tmp_path / "compatible")
    folder = compatible.prepare_ligands(ligands=[{"id": "ethanol", "smiles": "CCO"}])
    rows = json.loads((folder / "preparation_manifest.json").read_text())
    publication = rows[0]["preparation"]["publication"]
    assert rows[0]["status"] == "ok" and publication["mode"] == "committed_directory"
    assert publication["atomic_directory_visibility"] is False


def test_pipeline_refuses_pending_managed_library_without_resetting_prior_context(tmp_path):
    from prodock import reuse

    p = pipeline(tmp_path)
    p._ligand_preparation_records = [{"status": "previous"}]
    library = tmp_path / "pending"
    library.mkdir()
    (library / reuse.PUBLICATION_PENDING).write_text("{}")
    (library / "ligand.pdbqt").write_text("incomplete publication")
    with pytest.raises(FileNotFoundError):
        p.prepare_ligands(ligand_dir=library)
    assert p._ligand_preparation_records == [{"status": "previous"}]
    with pytest.raises(FileNotFoundError):
        p.build_campaign(receptor_specs=[], ligand_dir=library)
