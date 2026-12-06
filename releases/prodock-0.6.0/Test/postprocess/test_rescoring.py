"""Adapter contracts; fake binaries perform no molecular scoring."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from prodock.database import PoseDatabase
from prodock.postprocess.rescoring import (
    RescoringPipeline,
    available_methods,
    rank_consensus,
)
from prodock.postprocess.rescoring.core import _energy, _potential, _rfscore
from prodock.postprocess.gnina_rescore import RescoringError


def mol():
    m = Chem.MolFromSmiles("CCO")
    c = Chem.Conformer(3)
    c.Set3D(True)
    for i in range(3):
        c.SetAtomPosition(i, (float(i), 1.0, 0.5))
    m.AddConformer(c)
    m.SetProp("_Name", "original name")
    m.SetProp("original_score", "-8")
    return m


def frame():
    return pd.DataFrame(
        [
            dict(
                pose_id=f"p{i}",
                receptor_id="R",
                ligand_id="L",
                engine="smina",
                pose_rank=i,
                affinity=-10 + i,
                mol=mol(),
            )
            for i in [1, 2]
        ]
    )


@pytest.fixture
def setup(tmp_path):
    script = (
        f"#!{sys.executable}\n"
        + r"""
import sys,pathlib,csv,time
a=sys.argv[1:];kind=pathlib.Path(sys.argv[0]).name
if a==['--version'] or a==['--help']:
 print('fake 1.0');sys.exit(0)
assert not {'--minimize','--local_only','--randomize_only'} & set(a)
if kind=='obabel':
 p=pathlib.Path(a[a.index('-isdf')+1]); dest=pathlib.Path(a[a.index('-O')+1])
 text="""
        + repr(
            "@<TRIPOS>MOLECULE\nPOSE\n3 2 0 0 0\nSMALL\nNO_CHARGES\n@<TRIPOS>ATOM\n1 C1 0 1 .5 C.3 1 LIG 0\n2 C2 1 1 .5 C.3 1 LIG 0\n3 O3 2 1 .5 O.3 1 LIG 0\n@<TRIPOS>BOND\n1 1 2 1\n2 2 3 1\n"
        )
        + r"""
 dest.write_text(text);sys.exit(0)
if kind=='rfscorevs':
 p=pathlib.Path(a[a.index('--receptor')+2])
else:p=pathlib.Path(a[a.index('--ligand')+1])
name=p.read_text().splitlines()[0]
if name=='fail':print('deliberate failure',file=sys.stderr);sys.exit(2)
if name=='timeout':time.sleep(2)
if kind=='rfscorevs':
 with pathlib.Path(a[a.index('-O')+1]).open('w') as f:
  w=csv.writer(f);w.writerow(['name','RFScoreVS_v2']);w.writerow([name,7 if name=='p2' else 5])
elif kind in ['korp_pl','convex_pl']:
 print('Number of decoys: 1')
 print('model 0, '+('energy' if kind=='korp_pl' else 'score')+' = '+('7' if kind=='convex_pl' else '-7'))
else:
 assert '--score_only' in a
 print('Affinity: '+('-9' if name=='p2' else '-7')+' (kcal/mol)')
 if '--cnn_scoring' in a and a[a.index('--cnn_scoring')+1]=='rescore':
  print('CNNscore: '+('0.8' if name=='p2' else '0.2'));print('CNNaffinity: 6')
"""
    )
    binaries = {}
    for name in [
        "gnina",
        "smina",
        "linf9",
        "rfscorevs",
        "korp_pl",
        "convex_pl",
        "obabel",
    ]:
        path = tmp_path / name
        path.write_text(script)
        path.chmod(0o755)
        binaries[name] = str(path)
    pdb, pdbqt = tmp_path / "r.pdb", tmp_path / "r.pdbqt"
    pdb.write_text(
        "".join(
            f"ATOM  {i:5d} {name:^4s} ALA A   1    {float(i):8.3f}{0.:8.3f}{0.:8.3f}  1.00 20.00           C\n"
            for i, name in enumerate(["N", "CA", "C"], 1)
        )
    )
    pdbqt.write_text("REMARK test\n")
    return binaries, {"R": {"pdb": pdb, "pdbqt": pdbqt}}


def test_all_methods_and_originals(setup, tmp_path):
    binaries, receptors = setup
    methods = [m["name"] for m in available_methods()]
    assert len(methods) == 14
    poses = frame()
    coords = [m.GetConformer().GetPositions().copy() for m in poses.mol]
    pipeline = RescoringPipeline(methods, executables=binaries)
    assert all(v["available"] for v in pipeline.check_dependencies().values())
    result = pipeline.rescore(poses, receptors)
    assert len(result.scores) == 28 and result.scores.status.eq("ok").all()
    assert result.scores["rank"].notna().all()
    assert result.top_poses("vina").pose_id.tolist() == ["p2"]
    assert result.top_poses("gnina_cnnscore").pose_id.tolist() == ["p2"]
    assert len([c for c in result.provenance["calls"] if c["method"] == "gnina"]) == 2
    for m, xyz in zip(poses.mol, coords):
        np.testing.assert_array_equal(m.GetConformer().GetPositions(), xyz)
        assert m.GetProp("_Name") == "original name"
    assert result.poses.affinity.tolist() == [-9, -8]
    consensus = result.consensus(["vina", "gnina_cnnscore", "rfscorevs"])
    assert consensus.iloc[0].pose_id == "p2"
    result.export(tmp_path / "export", consensus=consensus)
    assert (tmp_path / "export/consensus.csv").exists()
    assert json.loads((tmp_path / "export/provenance.json").read_text())["consensus"][
        "methods"
    ] == ["vina", "gnina_cnnscore", "rfscorevs"]
    saved = list(Chem.SDMolSupplier(str(tmp_path / "export/poses.sdf"), removeHs=False))
    assert [m.GetProp("_Name") for m in saved] == ["original name"] * 2
    with pytest.raises(FileExistsError):
        result.export(tmp_path / "export")


def test_partial_failures_are_not_ranked(setup):
    binaries, receptors = setup
    poses = frame()
    poses.loc[1, "pose_id"] = "fail"
    result = RescoringPipeline(
        ["vina", "gnina_cnnscore"], executables=binaries, on_error="record"
    ).rescore(poses, receptors)
    assert result.scores.status.eq("failed").sum() == 2
    assert result.scores["rank"].isna().all()
    assert len(result.top_poses("vina")) == 0
    with pytest.raises(RescoringError):
        result.consensus(["vina", "gnina_cnnscore"])
    with pytest.raises(RescoringError, match="fail / vina"):
        RescoringPipeline(["vina"], executables=binaries).rescore(poses, receptors)


def test_missing_dependency_and_required_pdb(setup):
    binaries, receptors = setup
    binaries["rfscorevs"] = "/does/not/exist"
    p = RescoringPipeline(["rfscorevs"], executables=binaries, on_error="record")
    assert not p.check_dependencies()["rfscorevs"]["available"]
    result = p.rescore(frame(), receptors)
    assert result.scores.status.eq("failed").all()
    with pytest.raises(RescoringError, match="prepared receptor PDB"):
        RescoringPipeline(["korp_pl"], executables=binaries).rescore(
            frame(), {"R": receptors["R"]["pdbqt"]}
        )


def test_gnina_empirical_options_and_timeout(setup):
    binaries, receptors = setup
    only = {"gnina": binaries["gnina"]}
    result = RescoringPipeline(["vinardo"], executables=only).rescore(
        frame(), receptors
    )
    cmd = result.provenance["calls"][0]["command"]
    assert cmd[cmd.index("--cnn_scoring") + 1] == "none" and "--no_gpu" in cmd
    poses = frame().iloc[:1].copy()
    poses.loc[0, "pose_id"] = "timeout"
    with pytest.raises(RescoringError):
        RescoringPipeline(["vina"], executables=binaries, timeout=0.1).rescore(
            poses, receptors
        )


def test_mol2_coordinate_guard(setup):
    binaries, receptors = setup
    poses = frame()
    poses.at[0, "mol"].GetConformer().SetAtomPosition(0, (20, 20, 20))
    with pytest.raises(RescoringError, match="MOL2 conversion changed"):
        RescoringPipeline(["korp_pl"], executables=binaries).rescore(poses, receptors)


def test_group_and_tie_consensus(setup):
    binaries, receptors = setup
    poses = frame()
    other = poses.iloc[0].copy()
    other["pose_id"] = "p3"
    other["engine"] = "vina"
    poses = pd.concat([poses, other.to_frame().T], ignore_index=True)
    result = RescoringPipeline(
        ["vina", "gnina_cnnaffinity"], executables=binaries
    ).rescore(poses, receptors)
    ranks = result.consensus(["vina", "gnina_cnnaffinity"])
    assert ranks.consensus_rank.eq(1).sum() == 2
    pooled = RescoringPipeline(
        ["vina", "gnina_cnnaffinity"], executables=binaries
    ).rescore(poses, receptors, pool_engines=True)
    assert (
        pooled.consensus(["vina", "gnina_cnnaffinity"]).consensus_rank.eq(1).sum() == 1
    )
    scores = result.scores.copy()
    scores["score"] = 1.0
    tied = rank_consensus(scores, methods=["vina", "gnina_cnnaffinity"])
    assert tied[tied.engine == "smina"].consensus_score.eq(0.5).all()


@pytest.mark.parametrize(
    "parser,text",
    [
        (_energy, ""),
        (_energy, "Affinity: nan"),
        (_energy, "Affinity: -1\nAffinity: -2"),
        (_potential, "model 0, energy = inf"),
        (_potential, "model 0, energy = -3\nmodel 1, energy = -4"),
    ],
)
def test_bad_output(parser, text):
    with pytest.raises(RescoringError):
        parser(text)


def test_rf_identity_guard(tmp_path):
    p = tmp_path / "score.csv"
    p.write_text("name,RFScoreVS_v2\nwrong,6\n")
    with pytest.raises(RescoringError, match="identity"):
        _rfscore(p, "expected")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"methods": "vina"},
        {"methods": []},
        {"methods": ["unknown"]},
        {"methods": ["vina", "vina"]},
        {"methods": ["vina"], "cpu": 0},
        {"methods": ["vina"], "cnn": "--minimize"},
        {"methods": ["vina"], "timeout": float("nan")},
        {"methods": ["vina"], "on_error": "skip"},
    ],
)
def test_options(kwargs):
    with pytest.raises(ValueError):
        RescoringPipeline(**kwargs)


def test_database_and_nested_rollback(setup, tmp_path):
    binaries, receptors = setup
    with PoseDatabase(tmp_path / "poses.sqlite") as db:
        for row in frame().to_dict("records"):
            db.upsert_pose(**row)
        before = {
            t: list(map(tuple, db.connection.execute("SELECT * FROM " + t)))
            for t in ["poses", "pose_scores"]
        }
        scorer = RescoringPipeline(["vina", "rfscorevs"], executables=binaries)
        db.connection.execute("BEGIN")
        result = scorer.rescore_database(db, receptors)
        assert db.connection.in_transaction
        db.connection.rollback()
        assert (
            db.connection.execute(
                "SELECT name FROM sqlite_master WHERE name='rescore_runs'"
            ).fetchone()
            is None
        )
        scorer.rescore_database(db, receptors)
        scorer.rescore_database(db, receptors)
        assert (
            db.connection.execute("SELECT COUNT(*) FROM rescore_results").fetchone()[0]
            == 8
        )
        assert before == {
            t: list(map(tuple, db.connection.execute("SELECT * FROM " + t)))
            for t in before
        }


def test_changed_source_database_rejected(setup, tmp_path, monkeypatch):
    binaries, receptors = setup
    with PoseDatabase(tmp_path / "poses.sqlite") as db:
        for row in frame().to_dict("records"):
            db.upsert_pose(**row)
        scorer = RescoringPipeline(["vina"], executables=binaries)
        original = scorer.rescore

        def change(*args, **kwargs):
            result = original(*args, **kwargs)
            db.connection.execute("UPDATE pose_scores SET affinity=99")
            db.connection.commit()
            return result

        monkeypatch.setattr(scorer, "rescore", change)
        with pytest.raises(RescoringError, match="changed during scoring"):
            scorer.rescore_database(db, receptors)


@pytest.mark.parametrize("gpu", [False, True])
def test_cli(setup, tmp_path, capsys, gpu):
    from prodock.postprocess.rescoring.cli import main

    binaries, receptors = setup
    source = tmp_path / "poses.sdf"
    with Chem.SDWriter(str(source)) as w:
        for m in frame().mol:
            w.write(m)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            dict(
                methods=["vina", "gnina_cnnscore"],
                gpu=gpu,
                gpu_device=0 if gpu else None,
                executables=binaries,
                consensus_methods=["vina", "gnina_cnnscore"],
            )
        )
    )
    main(
        [
            "--config",
            str(config),
            "--poses",
            str(source),
            "--receptor-pdbqt",
            str(receptors["R"]["pdbqt"]),
            "--receptor-id",
            "R",
            "--ligand-id",
            "L",
            "--engine",
            "smina",
            "--output-dir",
            str(tmp_path / "cli"),
        ]
    )
    assert (tmp_path / "cli/consensus.csv").exists()
    assert (tmp_path / "cli/provenance.json").exists()


@pytest.mark.parametrize(
    "backend,label", [("korp_pl", "energy"), ("convex_pl", "score")]
)
def test_verified_nonzero_potential_exit(setup, tmp_path, monkeypatch, backend, label):
    from prodock.postprocess.rescoring import core

    binary = tmp_path / "potential"
    output = f"Number of decoys: 1\nmodel 0, {label} = 4.5\n"
    binary.write_text(f"#!{sys.executable}\nprint({output!r})\nraise SystemExit(1)\n")
    binary.chmod(0o755)
    pipeline = RescoringPipeline([backend])
    with pytest.raises(RescoringError, match="Exit 1"):
        pipeline._run([str(binary)], tmp_path, potential_backend=backend)
    monkeypatch.setitem(core._POTENTIAL_EXIT1_BUILDS, backend, core._sha256(binary))
    stdout, evidence = pipeline._run([str(binary)], tmp_path, potential_backend=backend)
    assert core._potential(stdout, backend) == 4.5
    assert evidence["returncode"] == 1 and "exit_compatibility" in evidence
    with pytest.raises(RescoringError):
        pipeline._run([str(binary)], tmp_path)  # never applies to other adapters
    for text in [
        output + "ERROR: invalid receptor\n",
        output + "model 1, score = 7\n",
        output.replace("4.5", "nan"),
        output.replace("decoys: 1", "decoys: 0"),
    ]:
        binary.write_text(f"#!{sys.executable}\nprint({text!r})\nraise SystemExit(1)\n")
        monkeypatch.setitem(core._POTENTIAL_EXIT1_BUILDS, backend, core._sha256(binary))
        with pytest.raises(RescoringError):
            pipeline._run([str(binary)], tmp_path, potential_backend=backend)


@pytest.mark.parametrize("method", ["korp_pl", "convex_pl", "convex_plr"])
def test_invalid_protein_is_rejected_before_scoring(setup, method):
    binaries, receptors = setup
    receptors["R"]["pdb"].write_text("not a protein\n")
    with pytest.raises(RescoringError, match="protein ATOM records"):
        RescoringPipeline([method], executables=binaries).rescore(frame(), receptors)


def test_potential_output_and_direction():
    assert _potential("Number of decoys: 1\nmodel 0, energy = -6") == -6
    assert _potential("Number of decoys: 1\nmodel 0, score = 7", "convex_pl") == 7
    with pytest.raises(RescoringError):
        _potential("Number of decoys: 1\nmodel 0, energy = 7", "convex_pl")
    directions = {m["name"]: m["direction"] for m in available_methods()}
    assert directions["korp_pl"] == "min"
    assert directions["convex_pl"] == directions["convex_plr"] == "max"


def test_gpu_pipeline_device_and_cpu_empirical(setup):
    binaries, receptors = setup
    result = RescoringPipeline(
        ["gnina_cnnscore", "vinardo"],
        executables={"gnina": binaries["gnina"]},
        gpu=True,
        gpu_device=2,
    ).rescore(frame(), receptors)
    assert result.provenance["options"]["gpu_device"] == 2
    for call in result.provenance["calls"]:
        c = call["command"]
        if call["method"] == "gnina":
            assert "--no_gpu" not in c and c[c.index("--device") + 1] == "2"
        else:
            assert "--no_gpu" in c


def test_gpu_pipeline_fallback_recording(setup):
    from pathlib import Path

    binaries, receptors = setup
    b = Path(binaries["gnina"])
    b.write_text(
        b.read_text().replace(
            "print('CNNscore:",
            "print('WARNING: No GPU detected. CNN scoring will be slow.');print('CNNscore:",
        )
    )
    result = RescoringPipeline(
        ["gnina_cnnscore", "gnina_cnnaffinity", "vinardo"],
        executables=binaries,
        gpu=True,
        on_error="record",
    ).rescore(frame(), receptors)
    assert result.scores.status.eq("failed").sum() == 4
    assert result.scores[result.scores.method == "vinardo"].status.eq("ok").all()
    with pytest.raises(RescoringError, match="GPU requested"):
        RescoringPipeline(["gnina_cnnscore"], executables=binaries, gpu=True).rescore(
            frame(), receptors
        )


def test_gpu_requires_cnn_method():
    with pytest.raises(ValueError, match="CNN scoring"):
        RescoringPipeline(["vinardo"], gpu=True)
