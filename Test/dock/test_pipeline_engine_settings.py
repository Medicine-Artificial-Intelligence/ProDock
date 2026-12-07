"""Public engine configuration survives campaign serialization and task creation."""

from unittest.mock import patch, MagicMock

import pytest

from prodock.core import ProDockPipeline, PreparedReceptorSpec, prodock
from prodock.dock.batch import BatchDock


def campaign(pipeline, tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir(exist_ok=True)
    (inputs / "L.pdbqt").write_text("opaque dispatch fixture")
    receptor = tmp_path / "R.pdbqt"
    receptor.write_text("opaque dispatch fixture")
    specs = [PreparedReceptorSpec(name, receptor, (0, 0, 0), (20, 20, 20)) for name in ("R1", "R2")]
    return pipeline.build_campaign(receptor_specs=specs, ligand_dir=inputs)


def test_options_reach_saved_campaign_and_actual_tasks_without_aliasing(tmp_path):
    options = {
        "unidock": {"capability_receipt": tmp_path / "capability.json", "device": 0},
        "gnina": {"sdf_resonance_normalization": True, "cnn_scoring": "none"},
    }
    pipeline = ProDockPipeline(
        tmp_path / "project",
        engines=["unidock", "gnina"],
        cpu=1,
        seed=19,
        n_poses=50,
        exhaustiveness=8,
        engine_options=options,
        engine_executables={"unidock": "/opt/unidock", "gnina": "gnina"},
        progress=False,
    )
    options["unidock"]["device"] = 9
    plan = campaign(pipeline, tmp_path)
    path = pipeline.save_campaign(plan)
    batch = BatchDock.from_config(path)
    # Exercise the public config loader, including its engine-specific fields.
    from prodock.dock.config import BatchConfig

    config = BatchConfig.from_file(path)
    tasks = batch.create_tasks_from_receptors(config.receptors)
    assert len(tasks) == 4
    for task in tasks:
        assert task.seed == 19 and task.n_poses == 50 and task.exhaustiveness == 8
        if task.engine_name == "unidock":
            assert task.executable == "/opt/unidock"
            assert task.engine_options == {"capability_receipt": str(tmp_path / "capability.json"), "device": 0}
        else:
            assert task.executable == "gnina"
            assert task.engine_options["sdf_resonance_normalization"] is True
    plan.receptors[0].softwares[0].extra["engine_options"]["device"] = 4
    assert plan.receptors[1].softwares[0].extra["engine_options"]["device"] == 0
    assert pipeline.engine_options["unidock"]["device"] == 0


def test_defaults_leave_campaign_fields_unchanged(tmp_path):
    plan = campaign(ProDockPipeline(tmp_path / "p", engines=["vina"], progress=False), tmp_path)
    for receptor in plan.receptors:
        assert receptor.softwares[0].extra == {}


@pytest.mark.parametrize(
    "settings",
    [
        {"engine_options": []},
        {"engine_options": {"typo": {}}},
        {"engine_options": {"vina": []}},
        {"engine_options": {"vina": {1: 2}}},
        {"engine_options": {"vina": {"headroom": float("nan")}}},
        {"engine_options": {"vina": {"headroom": float("inf")}}},
        {"engine_executables": {"typo": "vina"}},
        {"engine_executables": {"vina": " "}},
        {"engine_executables": {"vina": 4}},
    ],
)
def test_invalid_explicit_settings_rejected(tmp_path, settings):
    with pytest.raises(ValueError):
        ProDockPipeline(tmp_path / "p", engines=["vina"], **settings)


def test_convenience_function_forwards_configuration(tmp_path):
    fake = MagicMock()
    with patch("prodock.core.ProDockPipeline", return_value=fake) as factory:
        result = prodock(
            tmp_path,
            engines=["gnina"],
            engine_options={"gnina": {"cnn_scoring": "none"}},
            engine_executables={"gnina": "/opt/gnina"},
        )
    assert factory.call_args.kwargs["engine_options"] == {"gnina": {"cnn_scoring": "none"}}
    assert factory.call_args.kwargs["engine_executables"] == {"gnina": "/opt/gnina"}
    assert result is fake.run.return_value
