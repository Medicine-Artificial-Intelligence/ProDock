"""Isolated scorer identity/error contracts; no pretrained models used here."""

import json
from pathlib import Path
import sys

import pandas as pd
import pytest
from rdkit import Chem
from prodock.postprocess.rescoring import experimental as learned
from prodock.reuse import file_hash


def fixture_pipeline(tmp_path):
    repo = tmp_path / "repo"
    (repo / "example").mkdir(parents=True)
    (repo / "trained_models").mkdir()
    interface = repo / "example/rtmscore.py"
    interface.write_text("# synthetic interface")
    model = repo / "trained_models/model.pth"
    model.write_text("synthetic model, never loaded")
    manifest = {
        "backend": "rtmscore",
        "source_commit": learned.SOURCES["rtmscore"]["commit"],
        "source_files": {"example/rtmscore.py": file_hash(interface)},
        "model_files": {"trained_models/model.pth": file_hash(model)},
        "environment_sha256": "0" * 64,
    }
    receipt = tmp_path / "manifest.json"
    receipt.write_text(json.dumps(manifest))
    # Retain this invocation path; resolving it would escape its environment.
    envbin = tmp_path / "environment/bin"
    envbin.mkdir(parents=True)
    interpreter = envbin / "python"
    interpreter.symlink_to(sys.executable)
    pipe = learned.LearnedRescoringPipeline(
        "rtmscore",
        python_executable=interpreter,
        repository=repo,
        manifest=receipt,
        model_name="model.pth",
        workers=1,
        batch_size=16,
    )
    return pipe, model, interpreter


def poses():
    mol = Chem.MolFromSmiles("CCO")
    conf = Chem.Conformer(3)
    conf.Set3D(True)
    for i in range(3):
        conf.SetAtomPosition(i, (float(i), float(i % 2), 0.1 * i))
    mol.AddConformer(conf)
    mol.SetProp("_Name", "original")
    return pd.DataFrame(
        [dict(pose_id="p" + str(i), receptor_id="R", ligand_id="L", engine="vina", mol=mol) for i in range(2)]
    )


def receptor(tmp_path):
    path = tmp_path / "pocket.pdb"
    path.write_text(
        "".join(
            f"ATOM  {i:5d} {name:^4} ALA A   1    {i:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C\n"
            for i, name in enumerate(["N", "CA", "C"], 1)
        )
    )
    return {"R": {"pdb": str(path), "pocket_definition": {"source": "synthetic_contract_test", "cutoff_A": 10}}}


def test_unexpected_and_nonfinite_predictions_rejected():
    with pytest.raises(ValueError):
        learned._parse_predictions([{"token": "wrong", "score": 1}], {"right"})
    with pytest.raises(ValueError):
        learned._parse_predictions([{"token": "a", "score": float("nan")}], {"a"})
    with pytest.raises(ValueError):
        learned._parse_predictions([{"token": "a", "score": 1}] * 2, {"a"})


def test_partial_batch_retains_failure_and_no_survivor_rank(tmp_path, monkeypatch):
    pipe, model, interpreter = fixture_pipeline(tmp_path)
    assert pipe.python == interpreter.absolute() and pipe.python != interpreter.resolve()
    frame = poses()
    before = [m.ToBinary() for m in frame.mol]

    def fake_run(command, **kwargs):
        assert kwargs["env"]["PYTHONNOUSERSITE"] == "1"
        path = Path(command[-1])
        request = json.loads(path.read_text())
        (path.parent / "response.json").write_text(
            json.dumps(
                {
                    "environment_sha256": "0" * 64,
                    "scores": [{"token": request["inputs"][0]["token"], "score": 2.0}],
                }
            )
        )
        return 0

    monkeypatch.setattr(learned, "run_captured", fake_run)
    result = pipe.rescore(frame, receptor(tmp_path))
    assert list(result.scores.status) == ["ok", "failed"] and result.scores["rank"].isna().all()
    assert [m.ToBinary() for m in frame.mol] == before
    assert result.provenance["scientific_status"] == "experimental_unqualified"


def test_model_mutation_rejected(tmp_path, monkeypatch):
    pipe, model, _ = fixture_pipeline(tmp_path)

    def fake_run(command, **kwargs):
        assert kwargs["env"]["PYTHONNOUSERSITE"] == "1"
        path = Path(command[-1])
        request = json.loads(path.read_text())
        (path.parent / "response.json").write_text(
            json.dumps(
                {
                    "environment_sha256": "0" * 64,
                    "scores": [{"token": r["token"], "score": 2.0} for r in request["inputs"]],
                }
            )
        )
        model.write_text("changed")
        return 0

    monkeypatch.setattr(learned, "run_captured", fake_run)
    with pytest.raises(ValueError, match="asset changed"):
        pipe.rescore(poses(), receptor(tmp_path))
