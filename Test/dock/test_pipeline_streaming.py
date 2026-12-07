"""Public option contracts; molecular integration is exercised in Slurm smoke."""

from unittest.mock import MagicMock, patch

import pytest

from prodock.core import ProDockPipeline, PreparedReceptorSpec, prodock
from prodock.dock.batch import BatchDock
from prodock.dock.campaign import Campaign
from prodock.dock.config import BatchConfig


def test_streaming_and_native_format_defaults_are_compatible(tmp_path):
    pipeline = ProDockPipeline(tmp_path, engines=["vina"], progress=False)
    assert pipeline.pipeline_streaming is False
    assert pipeline.docking_output_format == "pdbqt"


@pytest.mark.parametrize(
    "options",
    [
        {"pipeline_streaming": "yes"},
        {"docking_output_format": "mol2"},
        {"engines": ["vina"], "docking_output_format": "sdf"},
    ],
)
def test_invalid_new_options_fail_explicitly(tmp_path, options):
    with pytest.raises(ValueError):
        ProDockPipeline(tmp_path, **options)


def test_native_sdf_campaign_roundtrip_separates_engine_destinations(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "L.sdf").write_text("opaque configuration fixture")
    receptor = tmp_path / "R.pdbqt"
    receptor.write_text("opaque configuration fixture")
    pipeline = ProDockPipeline(
        tmp_path / "project",
        engines=["gnina", "smina"],
        ligand_output_format="sdf",
        docking_output_format="sdf",
        progress=False,
    )
    plan = pipeline.build_campaign(
        receptor_specs=[PreparedReceptorSpec("R", receptor, (0, 0, 0), (20, 20, 20))], ligand_dir=inputs
    )
    first, second = plan.receptors[0].softwares
    assert first.ligands[0] is not second.ligands[0]
    assert first.ligands[0].out.endswith("/gnina/L_docked.sdf")
    assert second.ligands[0].out.endswith("/smina/L_docked.sdf")
    path = pipeline.save_campaign(plan)
    config = BatchConfig.from_file(path)
    tasks = BatchDock.from_config(config).create_tasks_from_receptors(config.receptors)
    assert len(tasks) == 2 and len({task.out_path for task in tasks}) == 2
    assert all(task.out_path.endswith(".sdf") for task in tasks)
    assert Campaign.load_json(path).to_dict() == plan.to_dict()


def test_convenience_function_forwards_optional_streaming_and_format(tmp_path):
    fake = MagicMock()
    with patch("prodock.core.ProDockPipeline", return_value=fake) as constructor:
        prodock(tmp_path, engines=["gnina"], pipeline_streaming=True, docking_output_format="sdf")
    assert constructor.call_args.kwargs["pipeline_streaming"] is True
    assert constructor.call_args.kwargs["docking_output_format"] == "sdf"
