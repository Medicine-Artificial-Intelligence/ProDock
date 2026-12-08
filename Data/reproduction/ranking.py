"""Recompute compound-level rankings from the published features and frozen splits."""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from prodock.postprocess.rescoring import CompoundRanker

DATA = Path(__file__).resolve().parent / "data"


def predicted(model, rows):
    by_id = {r["id"]: r["model_score"] for r in model.rank(rows)}
    return [-1e12 if by_id[r["id"]] is None else by_id[r["id"]] for r in rows]


def refit(train, test, splits, mode, small=False):
    settings = CompoundRanker.select_parameters(train, splits, mode=mode, small=small)
    return predicted(CompoundRanker.fit(train, mode=mode, **settings), test)


def model_scores(name, rows, datasets, plans, mode, frozen):
    if name.startswith("esr1"):
        if frozen and name == "esr1_prodock":
            return predicted(CompoundRanker.from_esr1_study(mode), rows)
        train = datasets[name + "_train"]
        lookup = {r["id"]: i for i, r in enumerate(train)}
        splits = [
            ([lookup[k] for k in f["fit_ids"]], [lookup[k] for k in f["assessment_ids"]])
            for f in plans["esr1"]
        ]
        return refit(train, rows, splits, mode)
    cohort = name.split("_")[0]
    plan = plans[cohort]
    assert [r["id"] for r in rows] == plan["ids"]
    scores = np.full(len(rows), np.nan)
    for fold in plan["folds"]:
        train = [rows[i] for i in fold["train"]]
        test = [rows[i] for i in fold["test"]]
        splits = [(f["train"], f["test"]) for f in fold["inner"]]
        assert np.isnan(scores[fold["test"]]).all()
        scores[fold["test"]] = refit(train, test, splits, mode, small=cohort == "egfr48")
    assert np.isfinite(scores).all()
    return scores


def metrics(rows, scores, numeric_ids):
    labels = np.array([r["label"] for r in rows])
    ids = [int(r["id"]) if numeric_ids else r["id"] for r in rows]
    order = np.lexsort((ids, -np.array(scores)))
    result = {"AP": average_precision_score(labels, scores), "AUC": roc_auc_score(labels, scores)}
    for suffix, k in [("1", math.ceil(0.01 * len(rows))), ("10", math.ceil(0.1 * len(rows))), ("20", 20)]:
        hits = int(sum(labels[order[:k]]))
        result["hits" + suffix] = hits
        if suffix != "20":
            result["EF" + suffix] = hits / (k * labels.mean())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    with gzip.open(DATA / "ranking.json.gz") as stream:
        source = json.load(stream)
    datasets, plans = source["datasets"], source["plans"]
    names = sorted({k.removesuffix("_validation") for k in datasets if not k.endswith("_train")})
    parser.add_argument("dataset", choices=["all", *names])
    parser.add_argument(
        "--refit", action="store_true", help="Refit the two packaged ProDock ESR1 models too."
    )
    parser.add_argument("--raw-only", action="store_true", help="Skip supervised fits.")
    args = parser.parse_args()
    with (DATA / "ranking-reference.csv").open() as stream:
        reference = {(r["dataset"], r["method"]): r for r in csv.DictReader(stream)}
    for name in names if args.dataset == "all" else [args.dataset]:
        esr = name.startswith("esr1")
        rows = datasets[name + "_validation" if esr else name]
        raw = [(-r["score"] if r["eligible"] else -1e12) for r in rows]
        results = {"raw_score": raw}
        if name.startswith("egfr48"):
            span = max(raw) - min(raw) + 1
            results["paper_contact_rule"] = [v + span * r["original_contact_flag"] for r, v in zip(rows, raw)]
        if not args.raw_only:
            for mode in ["score", "contacts"]:
                results["GB_" + mode] = model_scores(name, rows, datasets, plans, mode, not args.refit)
        for method, scores in results.items():
            actual = metrics(rows, scores, esr)
            print(
                name,
                method,
                "eligible",
                sum(r["eligible"] for r in rows),
                "/",
                len(rows),
                " ".join(f"{k}={v:.4f}" for k, v in actual.items()),
                flush=True,
            )
            paper = reference[name if name != "esr1_dockm8" else "esr1_dockm8_paper_sdf", method]
            for k, v in actual.items():
                tolerance = 0.005001 if k.startswith("EF") else 0.00005001
                if abs(v - float(paper[k])) > tolerance:
                    raise ValueError(f"{name} {method} {k}: expected {paper[k]}, obtained {v}")


if __name__ == "__main__":
    main()
