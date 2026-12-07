"""Software tests use a fake executable, never docking or CNN inference."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from prodock.database import PoseDatabase
from prodock.postprocess.gnina_rescore import GninaRescorer, RescoringError, _parse_scores, main


@pytest.fixture
def binary(tmp_path):
    path = tmp_path / "fake gnina"
    path.write_text(
        f"#!{sys.executable}\n"
        + """
import pathlib, sys, time
args = sys.argv[1:]
if args == ['--version']:
    print('GNINA fake test executable 1.1')
    sys.exit(0)
assert '--score_only' in args and args[args.index('--cnn_scoring') + 1] == 'rescore'
assert not {'--minimize', '--local_only', '--out'} & set(args)
assert pathlib.Path(args[args.index('--receptor') + 1]).exists()
text = pathlib.Path(args[args.index('--ligand') + 1]).read_text()
assert text.count('$$$$') == 1
name = text.splitlines()[0]
if name == 'fail':
    print('deliberate failure', file=sys.stderr)
    sys.exit(2)
if name == 'timeout':
    time.sleep(2)
if name == 'missing':
    print('Affinity: -4.5')
else:
    score = 0.8 if name == 'high' else 0.2
    print(f'CNNscore: {score}\\nCNNaffinity: 6.5\\nAffinity: -4.5 (kcal/mol)')
"""
    )
    path.chmod(0o755)
    return path


def mol(name="low"):
    value = Chem.MolFromSmiles("CCO")
    conf = Chem.Conformer(3)
    conf.Set3D(True)
    for i in range(3):
        conf.SetAtomPosition(i, (float(i), 0.5, 1.25))
    value.AddConformer(conf)
    value.SetProp("_Name", name)
    value.SetProp("original_affinity", "-8.75")
    return value


@pytest.fixture
def receptor(tmp_path):
    path = tmp_path / "receptor.pdbqt"
    path.write_text("REMARK fake receptor for subprocess unit tests\n")
    return path


def poses():
    return pd.DataFrame(
        [
            dict(
                pose_id="p1", receptor_id="R", ligand_id="L", engine="smina", pose_rank=1, affinity=-9.0, mol=mol()
            ),
            dict(
                pose_id="p2",
                receptor_id="R",
                ligand_id="L",
                engine="smina",
                pose_rank=2,
                affinity=-8.0,
                mol=mol("high"),
            ),
        ]
    )


def test_rank_provenance_and_preservation(binary, receptor):
    source = poses()
    original = source.copy()
    xyz = [m.GetConformer().GetPositions().copy() for m in source.mol]
    result = GninaRescorer(binary, cnn="test_model").rescore(source, {"R": receptor})
    assert result.pose_id.tolist() == ["p2", "p1"]
    assert result.gnina_rank.tolist() == [1, 2]
    assert result.pose_rank.tolist() == [2, 1]
    assert result.affinity.tolist() == [-8.0, -9.0]
    assert result.gnina_affinity.tolist() == [-4.5, -4.5]
    pd.testing.assert_frame_equal(source, original)
    for m, before in zip(source.mol, xyz):
        np.testing.assert_array_equal(m.GetConformer().GetPositions(), before)
    provenance = result.attrs["gnina_provenance"]
    assert len(provenance["executable_sha256"]) == 64
    assert provenance["cnn"] == "test_model"
    assert set(provenance["poses"]) == {"p1", "p2"}
    for entry in provenance["poses"].values():
        assert "--no_gpu" in entry["command"]
        assert "--cnn" in entry["command"]
        assert len(entry["input_sdf_sha256"]) == 64


def test_groups_ties_and_engine_pooling(binary, receptor):
    frame = poses()
    extra = frame.iloc[0].copy()
    extra["engine"], extra["pose_id"] = "vina", "a"
    frame = pd.concat([frame, extra.to_frame().T], ignore_index=True)
    other = frame.iloc[1].copy()
    other["ligand_id"], other["pose_id"] = "OTHER", "other"
    frame = pd.concat([frame, other.to_frame().T], ignore_index=True)
    scorer = GninaRescorer(binary)
    separate = scorer.rescore(frame, {"R": receptor})
    assert (separate.gnina_rank == 1).sum() == 3
    pooled = scorer.rescore(frame, {"R": receptor}, pool_engines=True)
    assert pooled[pooled.ligand_id == "L"].pose_id.tolist() == ["p2", "a", "p1"]
    assert (pooled.gnina_rank == 1).sum() == 2


@pytest.mark.parametrize(
    "log",
    [
        "",
        "CNNscore: 0.3\nCNNaffinity: 5\nAffinity: nan",
        "CNNscore: inf\nCNNaffinity: 5\nAffinity: -8",
        "CNNscore: 1.1\nCNNaffinity: 5\nAffinity: -8",
        "CNNscore: -0.1\nCNNaffinity: 5\nAffinity: -8",
        "CNNscore: foo\nCNNaffinity: 5\nAffinity: -8",
        "CNNscore: 0.3\nCNNscore: 0.4\nCNNaffinity: 5\nAffinity: -8",
    ],
)
def test_reject_invalid_scores(log):
    with pytest.raises(RescoringError):
        _parse_scores(log)


@pytest.mark.parametrize("name", ["fail", "missing", "timeout"])
def test_process_failures(binary, receptor, name):
    frame = poses().iloc[:1].copy()
    frame.at[0, "mol"] = mol(name)
    with pytest.raises(RescoringError, match="Pose p1"):
        GninaRescorer(binary, timeout=0.25).rescore(frame, {"R": receptor})


@pytest.mark.parametrize("invalid", ["duplicate_id", "missing_mol", "no_conformer", "nan", "2d", "empty"])
def test_reject_invalid_inputs(binary, receptor, invalid):
    frame = poses()
    if invalid == "duplicate_id":
        frame.loc[1, "pose_id"] = "p1"
    elif invalid == "missing_mol":
        frame.at[0, "mol"] = None
    elif invalid == "no_conformer":
        frame.at[0, "mol"].RemoveAllConformers()
    elif invalid == "nan":
        frame.at[0, "mol"].GetConformer().SetAtomPosition(0, (float("nan"), 0, 0))
    elif invalid == "2d":
        frame.at[0, "mol"].GetConformer().Set3D(False)
    else:
        frame = frame.iloc[:0]
    with pytest.raises(ValueError):
        GninaRescorer(binary).rescore(frame, {"R": receptor})


def snapshot(db):
    return {
        table: list(map(tuple, db.connection.execute(f"SELECT * FROM {table}")))
        for table in ["poses", "pose_scores"]
    }


def fill(db, frame):
    for row in frame.to_dict("records"):
        db.upsert_pose(**row)


def test_database_history_and_originals(binary, receptor, tmp_path):
    with PoseDatabase(tmp_path / "poses.db") as db:
        fill(db, poses())
        before = snapshot(db)
        scorer = GninaRescorer(binary)
        first = scorer.rescore_database(db, {"R": receptor})
        second = scorer.rescore_database(db, {"R": receptor})
        assert snapshot(db) == before
        assert first.gnina_run_id[0] != second.gnina_run_id[0]
        assert db.connection.execute("SELECT COUNT(*) FROM gnina_rescore_runs").fetchone()[0] == 2
        assert db.connection.execute("SELECT COUNT(*) FROM gnina_rescore_scores").fetchone()[0] == 4
        assert first.pose_id.tolist() == ["p2", "p1"]
        assert not db.connection.in_transaction
    with PoseDatabase(tmp_path / "poses.db") as db:
        assert db.connection.execute("SELECT COUNT(*) FROM gnina_rescore_scores").fetchone()[0] == 4


def test_database_failure_atomic_and_nested_transaction(binary, receptor, tmp_path):
    with PoseDatabase(tmp_path / "poses.db") as db:
        frame = poses()
        frame.at[1, "mol"] = mol("fail")
        fill(db, frame)
        before = snapshot(db)
        scorer = GninaRescorer(binary)
        with pytest.raises(RescoringError):
            scorer.rescore_database(db, {"R": receptor})
        assert snapshot(db) == before
        assert (
            db.connection.execute("SELECT name FROM sqlite_master WHERE name='gnina_rescore_runs'").fetchone()
            is None
        )
        fill(db, poses())
        db.connection.execute("BEGIN")
        scorer.rescore_database(db, {"R": receptor})
        assert db.connection.in_transaction
        db.connection.rollback()
        assert (
            db.connection.execute("SELECT name FROM sqlite_master WHERE name='gnina_rescore_runs'").fetchone()
            is None
        )


def test_cli_export_and_no_overwrite(binary, receptor, tmp_path):
    source = tmp_path / "poses.sdf"
    with Chem.SDWriter(str(source)) as writer:
        for m in poses().mol:
            writer.write(m)
    before = source.read_bytes()
    output = tmp_path / "result"
    args = [
        "--poses",
        str(source),
        "--receptor",
        str(receptor),
        "--ligand-id",
        "L",
        "--receptor-id",
        "R",
        "--engine",
        "smina",
        "--gnina",
        str(binary),
        "--output-dir",
        str(output),
    ]
    main(args)
    assert source.read_bytes() == before
    saved = list(Chem.SDMolSupplier(str(output / "ranked.sdf"), removeHs=False))
    assert [m.GetProp("_Name") for m in saved] == ["high", "low"]
    assert all(m.GetProp("original_affinity") == "-8.75" for m in saved)
    for m in saved:
        np.testing.assert_array_equal(m.GetConformer().GetPositions(), mol().GetConformer().GetPositions())
    assert len(json.loads((output / "provenance.json").read_text())["poses"]) == 2
    with pytest.raises(SystemExit):
        main(args)


def test_bad_options_and_missing_binary(binary):
    with pytest.raises(FileNotFoundError):
        GninaRescorer("/nonexistent/gnina")
    for kwargs in [dict(cpu=0), dict(timeout=0), dict(cnn="--minimize"), dict(seed=-1)]:
        with pytest.raises(ValueError):
            GninaRescorer(binary, **kwargs)


def test_changed_database_inputs_are_rejected(binary, receptor, tmp_path, monkeypatch):
    with PoseDatabase(tmp_path / "poses.db") as db:
        fill(db, poses())
        scorer = GninaRescorer(binary)
        original = scorer.rescore

        def changed(*args, **kwargs):
            result = original(*args, **kwargs)
            db.connection.execute("UPDATE pose_scores SET affinity=-100")
            db.connection.commit()
            return result

        monkeypatch.setattr(scorer, "rescore", changed)
        with pytest.raises(RescoringError, match="changed during rescoring"):
            scorer.rescore_database(db, {"R": receptor})
        assert (
            db.connection.execute("SELECT name FROM sqlite_master WHERE name='gnina_rescore_runs'").fetchone()
            is None
        )


def test_public_lazy_exports():
    from prodock.postprocess import GninaRescorer as public, RescoringError as error

    assert public is GninaRescorer
    assert error is RescoringError


@pytest.mark.parametrize("device", [None, 0, 2])
def test_gpu_device_command_and_provenance(binary, receptor, device, monkeypatch):
    # Logical device 2 needs three allocated tokens, even for a fake executable.
    visible = ",".join(f"GPU-test-allocation-{i}" for i in range(3))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    result = GninaRescorer(binary, gpu=True, gpu_device=device).rescore(poses(), {"R": receptor})
    p = result.attrs["gnina_provenance"]
    assert p["gpu_device"] == (0 if device is None else device)
    assert p["cuda_visible_devices"] == visible
    for call in p["poses"].values():
        c = call["command"]
        assert "--no_gpu" not in c
        assert c[c.index("--device") + 1] == str(p["gpu_device"])


@pytest.mark.parametrize(
    "options",
    [
        {"gpu": "yes"},
        {"gpu_device": 0},
        {"gpu": True, "gpu_device": -1},
        {"gpu": True, "gpu_device": True},
        {"gpu": True, "gpu_device": 0.5},
    ],
)
def test_bad_gpu_options(binary, options):
    with pytest.raises(ValueError):
        GninaRescorer(binary, **options)


def test_gpu_fallback_not_accepted(binary, receptor, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-test-allocation")
    binary.write_text(
        binary.read_text().replace(
            "score = 0.8", "print('WARNING: No GPU detected. CNN scoring will be slow.')\n    score = 0.8"
        )
    )
    with pytest.raises(RescoringError, match="GPU requested"):
        GninaRescorer(binary, gpu=True).rescore(poses(), {"R": receptor})
    assert len(GninaRescorer(binary).rescore(poses(), {"R": receptor})) == 2
