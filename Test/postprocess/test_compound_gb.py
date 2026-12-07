from importlib import import_module

import pytest

pytest.importorskip("sklearn")

CompoundGBRanker = import_module("prodock.postprocess.rescoring.gradient_boosting").CompoundGBRanker


def test_frozen_score_and_contacts_are_separate_and_keep_unknown_last():
    rows = [
        {"id": 10, "eligible": True, "score": -8.44386, "contacts": {}},
        {"id": 2, "eligible": True, "score": -8.44386, "contacts": {}},
        {"id": 1, "eligible": False},
    ]
    model = CompoundGBRanker.from_esr1_study("score")
    results = model.rank(rows)
    assert [r["id"] for r in results] == [2, 10, 1]
    assert results[0]["gb_score"] == pytest.approx(0.3588154114768561)
    assert results[-1]["gb_score"] is None
    contact_model = CompoundGBRanker.from_esr1_study("contacts")
    rows[0].pop("score")
    rows[0]["contacts"] = {"HBDonor": ["GLU353.A", "GLU353.A"]}
    ranked = contact_model.rank(rows)
    rows[0]["contacts"] = ["GLU353.A|HBDonor"]
    assert contact_model.rank(rows) == ranked


def test_fit_counts_compounds_and_excludes_failed_inputs():
    rows = [
        {"id": 1, "eligible": True, "label": 1, "contacts": ["A|H", "A|H"]},
        {"id": 2, "eligible": True, "label": 0, "contacts": []},
        {"id": 3, "eligible": False, "label": 1, "contacts": ["A|H"]},
    ]
    model = CompoundGBRanker.fit(rows, mode="contacts", min_support=2)
    assert model.vocabulary == frozenset()
    assert [r["gb_score"] for r in model.rank(rows)] == [0.5, 0.5, None]
    with pytest.raises(ValueError, match="one selected record"):
        model.rank([rows[0], rows[0]])
    with pytest.raises(ValueError, match="Invalid fitting/assessment"):
        CompoundGBRanker.select_parameters(rows, [([0, 1], [1, 2])], mode="contacts")
