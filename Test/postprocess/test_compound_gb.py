from importlib import import_module

import pytest

from prodock.postprocess.rescoring import CompoundRanker


def test_frozen_score_and_contacts_are_separate_and_keep_unknown_last():
    rows = [
        {"id": 10, "eligible": True, "score": -8.44386, "contacts": {}},
        {"id": 2, "eligible": True, "score": -8.44386, "contacts": {}},
        {"id": 1, "eligible": False},
    ]
    model = CompoundRanker.from_esr1_study("score")
    results = model.rank(rows)
    assert [r["id"] for r in results] == [2, 10, 1]
    assert results[0]["model_score"] == pytest.approx(0.3588154114768561)
    assert results[-1]["model_score"] is None
    legacy = import_module("prodock.postprocess.rescoring.gradient_boosting").CompoundGBRanker
    assert legacy.from_esr1_study("score").rank(rows)[0]["gb_score"] == results[0]["model_score"]
    contact_model = CompoundRanker.from_esr1_study("contacts")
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
    model = CompoundRanker.fit(rows, mode="contacts", min_support=2)
    assert model.vocabulary == frozenset()
    assert [r["model_score"] for r in model.rank(rows)] == [0.5, 0.5, None]
    with pytest.raises(ValueError, match="one selected record"):
        model.rank([rows[0], rows[0]])
    with pytest.raises(ValueError, match="Invalid fitting/assessment"):
        CompoundRanker.select_parameters(rows, [([0, 1], [1, 2])], mode="contacts")


@pytest.fixture
def training_rows():
    return [
        {"id": i, "eligible": True, "label": i % 2, "score": float(i % 2),
         "contacts": ["A|H"] if i % 2 else []}
        for i in range(12)
    ]


@pytest.mark.parametrize("name", ["RandomForestClassifier", "BaggingClassifier", "AdaBoostClassifier",
                                  "DecisionTreeClassifier", "KNeighborsClassifier"])
@pytest.mark.parametrize("mode", ["score", "contacts"])
def test_alternative_estimator_is_cloned_and_ranks_positive_class(training_rows, name, mode):
    from sklearn import ensemble, neighbors, tree

    classes = {cls.__name__: cls for cls in (
        ensemble.RandomForestClassifier, ensemble.BaggingClassifier, ensemble.AdaBoostClassifier,
        tree.DecisionTreeClassifier, neighbors.KNeighborsClassifier,
    )}
    estimator = classes[name]()
    if "random_state" in estimator.get_params():
        estimator.set_params(random_state=42)
    model = CompoundRanker.fit(training_rows, mode=mode, classifier=estimator)
    assert type(model.classifier) is type(estimator)
    assert not hasattr(estimator, "classes_")
    ranked = model.rank([training_rows[0], training_rows[1], {"id": 20, "eligible": False}])
    assert [r["id"] for r in ranked] == [1, 0, 20]
    assert ranked[0]["model_score"] > ranked[1]["model_score"]
    assert ranked[-1]["model_score"] is None


def test_select_custom_parameters_and_refit(training_rows):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.svm import LinearSVC

    assert isinstance(CompoundRanker.fit(training_rows, mode="score").classifier, HistGradientBoostingClassifier)
    forest = RandomForestClassifier(n_estimators=8, random_state=42)
    params = CompoundRanker.select_parameters(
        training_rows, [(range(6), range(6, 12)), (range(6, 12), range(6))],
        mode="contacts", classifier=forest, param_grid={"max_depth": [1, 2], "min_support": [2]},
    )
    assert params == {"max_depth": 1, "min_support": 2}
    model = CompoundRanker.fit(training_rows, mode="contacts", classifier=forest, **params)
    assert model.classifier.max_depth == 1
    assert forest.max_depth is None
    with pytest.raises(ValueError, match="predict_proba"):
        CompoundRanker.fit(training_rows, mode="score", classifier=LinearSVC())
