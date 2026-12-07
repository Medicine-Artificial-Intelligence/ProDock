from contextlib import closing
import threading
import pytest
from rdkit import Chem
from prodock.preprocess.ligand import audited as a
from prodock.preprocess.ligand.reuse import prepare_cached_result


def test_strict_profile_never_speculates(monkeypatch):
    calls = []

    def fake(reference, seed, attempt):
        calls.append(attempt)
        return reference, None, -1, 0.0

    monkeypatch.setattr(a, "_embed_attempt", fake)
    with pytest.raises(a.PreparationError, match="bounded deterministic"):
        a.prepare_ligand_result("CC", name="strict", profile="strict", embedding_workers=2)
    assert calls == [0]


def test_close_joins_speculative_worker(monkeypatch):
    done = threading.Event()

    def fake(reference, seed, attempt):
        if attempt == 2:
            done.set()
        return reference, None, 0, 0.0

    monkeypatch.setattr(a, "_embed_attempt", fake)
    with closing(a._embedding_candidates(Chem.MolFromSmiles("CC"), 42, 3, 2)) as it:
        next(it)
        next(it)
    assert done.is_set()


def test_cache_recipe_separates_execution_setting(tmp_path):
    args = dict(cache_dir=tmp_path / "cache", name="cached", max_iterations=200)
    serial, _ = prepare_cached_result("CCO", embedding_workers=1, **args)
    parallel, _ = prepare_cached_result("CCO", embedding_workers=2, **args)
    hit, _ = prepare_cached_result("CCO", embedding_workers=2, **args)
    assert serial.pdbqt == parallel.pdbqt == hit.pdbqt
    assert serial.metadata["reuse"]["key"] != parallel.metadata["reuse"]["key"]
    assert not parallel.metadata["reuse"]["hit"] and hit.metadata["reuse"]["hit"]
