"""Supervised compound ranking from saved docking results."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from importlib.resources import files
import gzip
import json
import math

import numpy as np
from scipy.special import expit
from sklearn.base import ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.validation import has_fit_parameter


def _strings(values):
    if isinstance(values, (str, bytes, Mapping)):
        raise ValueError("Expected a collection of strings")
    values = set(values)
    if any(not isinstance(v, str) or not v for v in values):
        raise ValueError("Expected nonempty strings")
    return values


def _contacts(row):
    contacts = row["contacts"]
    if isinstance(contacts, Mapping):
        return {f"{residue}|{kind}" for kind, residues in contacts.items() for residue in _strings(residues)}
    return _strings(contacts)


def _fit(features, labels, classifier, params):
    if set(labels) != {0, 1}:
        raise ValueError("Eligible training records must contain both binary classes")
    if classifier is None:
        classifier = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, random_state=42, early_stopping=False,
            max_leaf_nodes=7, min_samples_leaf=10, l2_regularization=1.0,
        )
    else:
        classifier = clone(classifier)
    classifier.set_params(**params)
    if not callable(getattr(classifier, "predict_proba", None)):
        raise ValueError("Supply a classifier with predict_proba for binary activity ranking")
    vectorizer = DictVectorizer(sparse=False)
    x = vectorizer.fit_transform(features)
    prior = float(np.mean(labels))
    if not x.shape[1]:
        return vectorizer, None, prior
    if has_fit_parameter(classifier, "sample_weight"):
        classifier.fit(x, labels, sample_weight=compute_sample_weight("balanced", labels))
    else:
        classifier.fit(x, labels)
    return vectorizer, classifier, prior


class _StudyTrees:
    """Evaluate the numerical splits and shrinkage-scaled leaves in the packaged study models."""

    classes_ = (0, 1)

    def __init__(self, record):
        self.intercept = record["intercept"]
        self.trees = record["trees"]

    def predict_proba(self, x):
        logits = np.full(len(x), self.intercept, dtype=float)
        for nodes in self.trees:
            for i, row in enumerate(x):
                node = nodes[0]
                while len(node) == 4:
                    feature, threshold, left, right = node
                    node = nodes[left if row[feature] <= threshold else right]
                logits[i] += node[0]
        positive = expit(logits)
        return np.column_stack((1.0 - positive, positive))


def _study_model(name):
    resource = files(__package__).joinpath("study_models", name + ".json.gz")
    with resource.open("rb") as f, gzip.open(f, "rt", encoding="utf8") as stream:
        record = json.load(stream)
    vectorizer = DictVectorizer(sparse=False).fit([{key: 0.0 for key in record["features"]}])
    if vectorizer.get_feature_names_out().tolist() != record["features"]:
        raise ValueError("Invalid feature ordering in packaged study model")
    return record, (vectorizer, _StudyTrees(record), record["prior"])


def _eligible(row):
    flag = row["eligible"]
    if not isinstance(flag, (bool, np.bool_)):
        raise ValueError("eligible must be a boolean")
    return flag


def _compound_features(row, mode, vocabulary):
    if mode == "contacts":
        return {"contact:" + key: 1.0 for key in _contacts(row) & vocabulary}
    value = float(row["score"])
    if not math.isfinite(value):
        raise ValueError("Eligible docking scores must be finite")
    return {"affinity": value}


@dataclass
class CompoundRanker:
    """Rank compounds for one receptor and endpoint using either scores or contacts."""

    vectorizer: DictVectorizer
    classifier: ClassifierMixin | _StudyTrees | None
    prior: float

    mode: str
    vocabulary: frozenset
    _score_key = "model_score"

    def _predict(self, features):
        if not features:
            return []
        if self.classifier is None:
            return [self.prior] * len(features)
        positive = list(self.classifier.classes_).index(1)
        return self.classifier.predict_proba(self.vectorizer.transform(features))[:, positive].tolist()

    @classmethod
    def from_esr1_study(cls, mode="contacts"):
        """Load the frozen ProDock ESR1 5UFX_A antagonist model for the chosen inputs."""
        if mode not in {"contacts", "score"}:
            raise ValueError("Use mode='contacts' or 'score'")
        record, model = _study_model("esr1_" + mode)
        vocabulary = (
            frozenset(key.removeprefix("contact:") for key in record["features"])
            if mode == "contacts"
            else frozenset()
        )
        return cls(*model, mode, vocabulary)

    @classmethod
    def fit(cls, rows, *, mode, min_support=5, classifier=None, **classifier_params):
        """Fit histogram gradient boosting or a fresh clone of a supplied probabilistic classifier."""
        if mode not in {"contacts", "score"} or not isinstance(min_support, int) or min_support < 1:
            raise ValueError("Use mode='contacts' or 'score' and positive integer min_support")
        rows = list(rows)
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Supply one selected record per compound")
        good = [r for r in rows if _eligible(r)]
        vocabulary = frozenset()
        if mode == "contacts":
            counts = Counter(c for row in good for c in _contacts(row))
            vocabulary = frozenset(c for c, n in counts.items() if n >= min_support)
        model = _fit(
            [_compound_features(r, mode, vocabulary) for r in good], [r["label"] for r in good],
            classifier, classifier_params,
        )
        return cls(*model, mode, vocabulary)

    def rank(self, rows):
        """Return all IDs, scores and ranks. Use integer IDs for numeric tie breaking."""
        rows = list(rows)
        ids = [r["id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("Supply one selected record per compound")
        eligible = [r for r in rows if _eligible(r)]
        scores = self._predict([_compound_features(r, self.mode, self.vocabulary) for r in eligible])
        values = dict(zip((r["id"] for r in eligible), scores))
        order = sorted(ids, key=lambda i: (-values.get(i, -math.inf), i))
        return [
            {"id": i, "rank": n, "eligible": i in values, self._score_key: values.get(i)}
            for n, i in enumerate(order, 1)
        ]

    @classmethod
    def select_parameters(cls, rows, splits, *, mode, small=False, classifier=None, param_grid=None):
        """Select by mean AP on training folds. Pass an estimator and its parameter grid to compare alternatives."""
        rows = list(rows)
        splits = [(list(tr), list(te)) for tr, te in splits]
        if not splits or len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Supply unique training compounds and at least one split")
        for tr, te in splits:
            if (
                not tr
                or not te
                or set(tr) & set(te)
                or min(tr + te) < 0
                or max(tr + te) >= len(rows)
                or len(set(tr)) != len(tr)
                or len(set(te)) != len(te)
            ):
                raise ValueError("Invalid fitting/assessment indices")
            if {rows[i]["label"] for i in te} != {0, 1}:
                raise ValueError("Each assessment fold must contain both classes")
        if param_grid is None and classifier is None:
            # Preserve the study's first-candidate tie breaking.
            grid = (
                dict(max_leaf_nodes=nodes, min_samples_leaf=leaf, l2_regularization=penalty)
                for nodes, leaf, penalty in product((3, 7), (2, 5) if small else (10, 30), (1.0, 10.0))
            )
        else:
            grid = ParameterGrid({} if param_grid is None else param_grid)
        candidates = []
        for settings in grid:
            params = {"min_support": 2 if small else 5, **settings}
            scores = []
            for tr, te in splits:
                model = cls.fit((rows[i] for i in tr), mode=mode, classifier=classifier, **params)
                by_id = {r["id"]: r for r in model.rank(rows[i] for i in te)}
                predictions = [by_id[rows[i]["id"]][cls._score_key] for i in te]
                scores.append(
                    average_precision_score(
                        [rows[i]["label"] for i in te], [-1e12 if v is None else v for v in predictions]
                    )
                )
            candidates.append((float(np.mean(scores)), params))
        best = max(score for score, _ in candidates)
        return next(params for score, params in candidates if best - score <= 1e-12)


class CompoundGBRanker(CompoundRanker):
    """Compatibility interface for callers using the original module path and gb_score field."""

    _score_key = "gb_score"
