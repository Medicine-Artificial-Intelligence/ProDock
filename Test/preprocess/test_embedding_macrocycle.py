"""Regression checks for macrocycle identity and ordered fallback execution."""

import threading
from contextlib import closing
import pytest
from rdkit import Chem
from prodock.preprocess.ligand import audited as a


def test_macrocycle_keeps_native_carbon_types():
    r = a.prepare_ligand_result("C1CCCCCCCCCCC1", name="ring")
    assert any(t.startswith("CG") for t in r.atom_map["serial_to_atom_type"].values())
    assert r.reference.GetNumAtoms() == 12


@pytest.mark.parametrize("bad_type", ["G0", "CG4", "B"])
def test_wrong_carbon_types_rejected(monkeypatch, bad_type):
    original = a.PDBQTWriterLegacy.write_string

    def corrupt(*args, **kwargs):
        text, ok, error = original(*args, **kwargs)
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if line.startswith(("ATOM", "HETATM")) and line.split()[-1] == "C":
                lines[i] = line.rstrip()[:-1] + bad_type
                break
        return "\n".join(lines) + "\n", ok, error

    monkeypatch.setattr(a.PDBQTWriterLegacy, "write_string", corrupt)
    with pytest.raises(a.PreparationError, match="elemental identity"):
        a.prepare_ligand_result("CCC", name="corruption")


def test_fallback_results_consumed_in_seed_order(monkeypatch):
    finished = threading.Event()
    calls = []

    def fake(reference, seed, attempt):
        calls.append(seed + attempt)
        if attempt == 1:
            assert finished.wait(5)
        if attempt == 2:
            finished.set()
        return reference, None, -1, 0.0

    monkeypatch.setattr(a, "_embed_attempt", fake)
    with closing(a._embedding_candidates(Chem.MolFromSmiles("CC"), 42, 3, 2)) as it:
        assert [x[0] for x in it] == [0, 1, 2]
    assert sorted(calls) == [42, 43, 44]


def test_first_success_does_not_launch_fallback(monkeypatch):
    calls = []

    def fake(reference, seed, attempt):
        calls.append(attempt)
        return reference, None, 0, 0.0

    monkeypatch.setattr(a, "_embed_attempt", fake)
    with closing(a._embedding_candidates(Chem.MolFromSmiles("CC"), 42, 3, 2)) as it:
        next(it)
    assert calls == [0]


@pytest.mark.parametrize("workers", [0, 3, True])
def test_invalid_worker_count(workers):
    with pytest.raises(ValueError, match="embedding_workers"):
        a.prepare_ligand_result("CC", name="bad", embedding_workers=workers)
