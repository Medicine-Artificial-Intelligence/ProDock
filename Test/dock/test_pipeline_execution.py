"""Public pipeline option dispatch; opaque fixtures, no docking computation."""

from unittest.mock import patch
import pandas as pd
import pytest
from prodock.core import ProDockPipeline, PreparedReceptorSpec
from prodock.dock.batch import BatchDock


def test_public_pipeline_preserves_timeout_checkpoint_and_resource_settings(tmp_path):
    receptor = tmp_path / "receptor.pdbqt"
    receptor.write_text("opaque fixture")
    ligands = tmp_path / "inputs"
    ligands.mkdir()
    (ligands / "L.pdbqt").write_text("opaque fixture")
    settings = {
        "timeout": 17,
        "cpu_budget": 2,
        "checkpoint_path": str(tmp_path / "checkpoint.sqlite"),
        "manifest_path": str(tmp_path / "manifest.json"),
        "resume": True,
    }
    pipeline = ProDockPipeline(
        tmp_path / "project",
        engines=["vina"],
        cpu=1,
        n_jobs=2,
        progress=False,
        docking_execution=settings,
        vina_reuse_maps=True,
    )
    captured = []

    def dispatch(config, **kwargs):
        batch = BatchDock.from_config(config, execution_options=kwargs["execution_options"])
        assert batch.timeout == 17 and batch.checkpoint_path == settings["checkpoint_path"]
        assert batch.cpu_budget == 2 and batch.n_jobs == 2 and batch.resume
        assert kwargs["vina_reuse_maps"] is True
        tasks = batch.create_tasks_from_receptors(config.receptors)
        assert len(tasks) == 1 and tasks[0].timeout == 17 and tasks[0].cpu == 1
        captured.extend(tasks)
        return []

    with (
        patch.object(
            pipeline,
            "prepare_receptors",
            return_value=[PreparedReceptorSpec("R", receptor, (0, 0, 0), (20, 20, 20))],
        ),
        patch.object(pipeline, "prepare_ligands", return_value=ligands),
        patch.object(pipeline, "crawl_poses", return_value=pd.DataFrame()),
        patch("prodock.core.BatchDock.run_from_config", side_effect=dispatch),
    ):
        result = pipeline.run(ligand_dir=ligands, save_to_database=False)
    assert result.docking_results == [] and len(captured) == 1
    assert result.receptor_pdb_by_id == {}


def test_interaction_receptor_map_remains_strict_and_retains_available_companions(tmp_path):
    pipeline = ProDockPipeline(tmp_path / "project", engines=["vina"], progress=False)
    first = tmp_path / "first.pdbqt"
    second = tmp_path / "second.pdbqt"
    specs = [
        PreparedReceptorSpec("first", first, (0, 0, 0), (20, 20, 20)),
        PreparedReceptorSpec("second", second, (0, 0, 0), (20, 20, 20)),
    ]
    first.with_suffix(".pdb").write_text("opaque companion")
    assert pipeline._build_receptor_pdb_map(specs, required=False) == {"first": first.with_suffix(".pdb")}
    with pytest.raises(FileNotFoundError, match="second.pdb"):
        pipeline._build_receptor_pdb_map(specs)


@pytest.mark.parametrize("value", [0, -1, True, float("nan"), float("inf"), "10"])
def test_invalid_execution_timeout_rejected_before_dispatch(value):
    with pytest.raises(ValueError, match="timeout"):
        BatchDock.from_config({"rows": []}, execution_options={"timeout": value})


def test_omitted_timeout_preserves_configured_default():
    assert BatchDock.from_config({"rows": [], "timeout": 23}).timeout == 23
    assert BatchDock.from_config({"rows": []}).timeout is None
