from pathlib import Path
import json
import pytest
from prodock.reuse import file_hash
from prodock.preprocess.receptor import meeko_templates as module
from prodock.preprocess.receptor import representation


def setup_input(tmp_path, enabled=True):
    source = tmp_path / "receptor.pdb"
    source.write_text("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00           C  \n")
    topology = tmp_path / "topology.json"
    topology.write_text("{}")
    context = {
        "receptor_sha256": file_hash(source),
        "topology_sha256": file_hash(topology),
        "added_geometry_repair": {"enabled": enabled, "report": {"requires_parameterized_graph_validation": True}},
    }
    (tmp_path / "preparation.json").write_text(json.dumps(context))
    exe = tmp_path / "fake_meeko"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)
    return source, exe


@pytest.mark.parametrize("defect", ["missing_topology", "changed_topology", "changed_receptor"])
def test_bound_context_rejected_before_execution(tmp_path, monkeypatch, defect):
    source, exe = setup_input(tmp_path)
    if defect == "missing_topology":
        (tmp_path / "topology.json").unlink()
    elif defect == "changed_topology":
        (tmp_path / "topology.json").write_text('{"changed":true}')
    else:
        source.write_text(source.read_text() + "REMARK changed\n")

    def unexpected(*a, **kw):
        raise AssertionError("Execution must not start")

    monkeypatch.setattr(module, "run_captured", unexpected)
    with pytest.raises(ValueError):
        module.prepare_meeko_receptor(source, tmp_path / "out", executable=exe)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("enabled", [True, False])
def test_graph_failure_prevents_publication(tmp_path, monkeypatch, enabled):
    source, exe = setup_input(tmp_path, enabled)

    def run(command, **kwargs):
        base = Path(command[command.index("-o") + 1])
        base.with_suffix(".pdbqt").write_text(source.read_text().splitlines()[0][:66] + "    0.000 C\n")
        base.with_suffix(".json").write_text("{}")
        kwargs["log"].write_text("fixture\n")
        return 0

    monkeypatch.setattr(module, "run_captured", run)

    def reject(*args):
        raise ValueError("Parameterized graph rejected")

    monkeypatch.setattr(representation, "validate_parameterized_receptor", reject)
    with pytest.raises(ValueError, match="Parameterized graph rejected"):
        module.prepare_meeko_receptor(source, tmp_path / "out", executable=exe)
    assert not (tmp_path / "out").exists()
    assert not list(tmp_path.glob(".meeko-receptor-*"))
