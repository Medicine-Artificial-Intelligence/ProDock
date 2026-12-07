"""Public scheduling compatibility, preflight and resume contract."""

from unittest.mock import patch
import pytest
from prodock.core import ProDockPipeline, prodock
from prodock.execution_mode import requested_mode, resolve, UNSET


@pytest.mark.parametrize(
    "mode,legacy,expected",
    [
        (UNSET, UNSET, "sequential"),
        (UNSET, False, "sequential"),
        (UNSET, True, "streaming"),
        ("auto", UNSET, "auto"),
        ("streaming", True, "streaming"),
        ("sequential", False, "sequential"),
    ],
)
def test_mode_compatibility(mode, legacy, expected):
    assert requested_mode(mode, legacy) == expected


@pytest.mark.parametrize(
    "mode,legacy",
    [
        ("auto", False),
        ("auto", True),
        ("streaming", False),
        ("sequential", True),
        (UNSET, None),
        (UNSET, 0),
        (None, UNSET),
        ("typo", UNSET),
    ],
)
def test_invalid_requests(mode, legacy):
    with pytest.raises(ValueError):
        requested_mode(mode, legacy)


@pytest.mark.parametrize(
    "settings,inputs",
    [
        ({"engines": ["unidock"]}, {"ligands": []}),
        ({"engines": ["gnina"]}, {"ligands": []}),
        ({"engines": ["vina"]}, {"ligand_dir": "prepared"}),
        ({"engines": ["vina"], "ligand_states": {"policy": "enumerate"}}, {"ligands": []}),
        ({"engines": ["vina"], "docking_execution": {"ordered": False}}, {"ligands": []}),
    ],
)
def test_unsupported_streaming_before_receptor_work(tmp_path, settings, inputs):
    pipeline = ProDockPipeline(tmp_path, execution_mode="streaming", cpu=1, **settings)
    with patch.object(pipeline, "prepare_receptors") as prepare:
        with pytest.raises(ValueError):
            pipeline.run(**inputs)
        prepare.assert_not_called()


def test_auto_records_pending_gate_and_prepared_route(tmp_path):
    pipeline = ProDockPipeline(tmp_path, execution_mode="auto", engines=["vina"], cpu=1)
    raw = resolve(pipeline, ligands=[], ligand_dir=None)
    assert raw["resolved_route"] == "sequential"
    assert raw["reason"] == "cpu_overlap_qualification_pending"
    prepared = resolve(pipeline, ligands=None, ligand_dir="inputs")
    assert prepared["reason"] == "prepared_inputs_dock_directly"


def test_wrapper_preserves_omission_and_explicit_none(tmp_path):
    with patch("prodock.core.ProDockPipeline") as factory:
        prodock(tmp_path)
        assert factory.call_args.kwargs["pipeline_streaming"] is UNSET
        assert factory.call_args.kwargs["execution_mode"] is UNSET
    with pytest.raises(ValueError):
        prodock(tmp_path, pipeline_streaming=None)


def test_recorded_route_cannot_change(tmp_path):
    pipeline = ProDockPipeline(tmp_path, execution_mode="streaming", engines=["vina"], cpu=1)
    with patch.object(pipeline, "prepare_receptors", side_effect=RuntimeError("stop")):
        with pytest.raises(RuntimeError):
            pipeline.run(ligands=[])
    sequential = ProDockPipeline(tmp_path, engines=["vina"], cpu=1)
    with patch.object(sequential, "prepare_receptors") as prepare:
        with pytest.raises(ValueError, match="Recorded execution route"):
            sequential.run(ligands=[])
        prepare.assert_not_called()
