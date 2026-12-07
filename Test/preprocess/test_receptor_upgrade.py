from pathlib import Path
import subprocess
import pytest

from prodock.preprocess.receptor import preserved
from prodock.preprocess.receptor import reuse
from prodock.preprocess.receptor.meeko_templates import prepare_meeko_receptor
from prodock.preprocess.gridbox import p2rank


def atom(element="C", x=1.0):
    return f"ATOM      1  CA  ALA A   1    {x:8.3f}{2.0:8.3f}{3.0:8.3f}  1.00  0.00          {element:>2}  "


def test_exclusive_atomic_publication(tmp_path):
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "done").write_text("complete")
    dest = tmp_path / "result"
    dest.mkdir()
    with pytest.raises(FileExistsError):
        reuse.publish_directory(staged, dest)
    assert staged.is_dir() and not (dest / "done").exists()
    dest.rmdir()
    reuse.publish_directory(staged, dest)
    assert (dest / "done").read_text() == "complete" and not staged.exists()


def test_cached_receptor_invalidation_and_corruption(tmp_path, monkeypatch):
    source = tmp_path / "input.pdb"
    source.write_text("input")
    calls = []

    def fake_prepare(src, dst, **options):
        calls.append(options)
        dst.mkdir()
        (dst / "receptor.pdb").write_text("output")
        (dst / "topology.json").write_text("{}")
        return {
            "receptor_pdb": str(dst / "receptor.pdb"),
            "topology_path": str(dst / "topology.json"),
            "input_path": str(src),
        }

    monkeypatch.setattr(preserved, "prepare_preserved_receptor", fake_prepare)
    monkeypatch.setattr(reuse, "_resources", lambda: {"forcefield.xml": "fakehash"})
    cache = tmp_path / "cache"
    one = reuse.prepare_preserved_cached(source, tmp_path / "one", cache_dir=cache, seed=1)
    two = reuse.prepare_preserved_cached(source, tmp_path / "two", cache_dir=cache, seed=1)
    assert len(calls) == 1 and not one["reuse"]["hit"] and two["reuse"]["hit"]
    assert Path(two["receptor_pdb"]).is_file() and "/two/" in two["topology_path"]
    (cache / "receptors" / one["reuse"]["key"] / "receptor.pdb").write_text("corrupt")
    three = reuse.prepare_preserved_cached(source, tmp_path / "three", cache_dir=cache, seed=1)
    assert len(calls) == 2 and not three["reuse"]["hit"]
    reuse.prepare_preserved_cached(source, tmp_path / "four", cache_dir=cache, seed=2)
    assert len(calls) == 3
    source.write_text("changed")
    reuse.prepare_preserved_cached(source, tmp_path / "five", cache_dir=cache, seed=2)
    assert len(calls) == 4


def test_receptor_cache_refuses_symlink(tmp_path, monkeypatch):
    source = tmp_path / "input"
    source.write_text("x")
    dest = tmp_path / "link"
    dest.symlink_to(tmp_path / "missing", target_is_directory=True)
    with pytest.raises(FileExistsError):
        reuse.prepare_preserved_cached(source, dest, cache_dir=tmp_path / "cache")


def test_cache_failure_never_publishes(tmp_path, monkeypatch):
    source = tmp_path / "input"
    source.write_text("x")
    monkeypatch.setattr(reuse, "_resources", lambda: {})

    def fail(src, dst, **kw):
        dst.mkdir()
        (dst / "receptor.pdb").write_text("partial")
        raise RuntimeError("failed")

    monkeypatch.setattr(preserved, "prepare_preserved_receptor", fail)
    with pytest.raises(RuntimeError):
        reuse.prepare_preserved_cached(source, tmp_path / "out", cache_dir=tmp_path / "cache")
    assert not (tmp_path / "out").exists()
    assert not list((tmp_path / "cache" / "receptors").glob("*/manifest.json"))


def make_executable(tmp_path):
    exe = tmp_path / "prank"
    exe.write_text("launcher")
    exe.chmod(0o755)
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "model.bin").write_text("frozen")
    return exe


def test_p2rank_keeps_all_pockets_and_no_implicit_box(tmp_path, monkeypatch):
    exe = make_executable(tmp_path)
    source = tmp_path / "protein.pdb"
    source.write_text(atom())

    def run(command, **kwargs):
        out = Path(command[command.index("-o") + 1])
        (out / (source.name + "_predictions.csv")).write_text(
            "name, rank, score, probability, center_x, center_y, center_z, residue_ids,"
            " surf_atom_ids\npocket1,1,10,0.9,1,2,3,A_1 A_2,1 2\n"
        )
        assert "-visualizations" in command
        return 0

    monkeypatch.setattr(p2rank, "run_captured", run)
    r = p2rank.predict_pockets(source, tmp_path / "out", executable=exe)
    assert r["selected_pocket"] is None and "box" not in r["pockets"][0]
    assert r["pockets"][0]["center"] == [1.0, 2.0, 3.0]
    assert Path(r["predictions_path"]).is_file()
    with pytest.raises(FileExistsError):
        p2rank.predict_pockets(source, tmp_path / "out", executable=exe)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_p2rank_rejects_nonfinite_centers(tmp_path, value):
    csv = tmp_path / "p.csv"
    csv.write_text("rank,score,probability,center_x,center_y,center_z\n1,1,0.2," + value + ",2,3\n")
    with pytest.raises(ValueError):
        p2rank._read_predictions(csv, None)


def test_meeko_retains_input_heavy_atoms(tmp_path, monkeypatch):
    import prodock.preprocess.receptor.meeko_templates as module

    exe = make_executable(tmp_path)
    source = tmp_path / "p.pdb"
    source.write_text(atom() + "\n")

    def run(command, **kwargs):
        base = Path(command[command.index("-o") + 1])
        base.with_suffix(".pdbqt").write_text(atom()[:66] + "    0.000 C\n")
        base.with_suffix(".json").write_text("{}")
        assert "--delete_bad_res" not in command
        return 0

    monkeypatch.setattr(module, "run_captured", run)
    r = prepare_meeko_receptor(source, tmp_path / "out", executable=exe)
    assert r["supplied_heavy_atoms_preserved"] == 1
    assert Path(r["paths"]["receptor.json"]).is_file()
    source.write_text(atom("B") + "\n")
    with pytest.raises(ValueError, match="lost/changed"):
        prepare_meeko_receptor(source, tmp_path / "bad", executable=exe)
    assert not (tmp_path / "bad").exists()


def test_p2rank_rejects_oversubscription_and_timeout_does_not_publish(tmp_path, monkeypatch):
    exe = make_executable(tmp_path)
    source = tmp_path / "p.pdb"
    source.write_text(atom())
    monkeypatch.setattr(p2rank, "cpu_allocation", lambda: 1)
    with pytest.raises(ValueError, match="CPU budget"):
        p2rank.predict_pockets(source, tmp_path / "over", executable=exe, threads=2)

    def timeout(command, **kwargs):
        assert kwargs["timeout"] == 1
        raise subprocess.TimeoutExpired(command, 1)

    monkeypatch.setattr(p2rank, "run_captured", timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        p2rank.predict_pockets(source, tmp_path / "out", executable=exe, timeout=1)
    assert not (tmp_path / "out").exists()
