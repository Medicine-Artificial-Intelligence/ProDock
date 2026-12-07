# Compound ranking

The standard ProDock installation includes `CompoundRanker` and both fitted ESR1 models.
Use one selected record per compound, for one receptor and one endpoint. Pass compact contacts as
an interaction type mapped to a list of author residue IDs, or as distinct `residue|interaction`
strings. Set `eligible=False` for missing or failed inputs. A successful profile with zero
contacts is eligible and has an empty contact collection.

```python
from prodock.postprocess.rescoring import CompoundRanker

rows = [
    {"id": 1, "eligible": True, "score": -8.1,
     "contacts": {"HBDonor": ["GLU353.A"]}},
    {"id": 2, "eligible": False},
]
contacts = CompoundRanker.from_esr1_study("contacts")
scores = CompoundRanker.from_esr1_study("score")
print(contacts.rank(rows))
print(scores.rank(rows))
```

The bundled models reproduce ProDock's ESR1 antagonist experiment on 5UFX chain A.
They were fitted on 3,086 eligible training compounds with scikit-learn 1.6.1. The contact
model uses binary residue/type presence and a vocabulary of 72 training contacts. The score
model uses one native docking score in the original sign convention. Both use 200 boosting
iterations, learning rate 0.05, balanced sample weights and seed 42. The models have 7 and
3 maximum leaf nodes respectively, minimum leaf size 10, and L2 penalties of 1 and 10.
The packaged files contain numeric trees and feature names. No training files are needed for inference.

The output contains `id`, `rank`, `eligible` and `model_score`. The score is the model's
estimated probability of activity (label 1). Higher scores rank first.
Scores are uncalibrated. Ineligible records have no score and rank last. Ties use the supplied
ID in ascending order. Supply integers for numeric ties (ESR1) or strings for lexical ties (EGFR).
Receptor-specific contacts require the same residue naming and interaction definitions at inference.

## Fit a model for another receptor or endpoint

Provide binary activity labels under `label`. Keep assessment compounds outside the training data.
For the manuscript grid, supply training-only index splits grouped by scaffold or chemical structure
as appropriate. Each fitting fold constructs its own feature vocabulary. The small-panel option
uses a minimum support of two compounds and leaf sizes 2 or 5. The standard grid uses a minimum
support of five and leaf sizes 10 or 30.

```python
params = CompoundRanker.select_parameters(training_rows, inner_splits, mode="contacts", small=False)
model = CompoundRanker.fit(training_rows, mode="contacts", **params)
shortlist = model.rank(assessment_rows)
```

For nested evaluation, repeat both calls independently in each outer training fold. For the EGFR
48-compound study, the input adapter used the median native rank-1 score across three seeds and
contacts found in at least two seeds. For the larger EGFR study, it used one native selected pose
per receptor. These study-specific aggregation and splitting steps precede the ranker. The EGFR
experiments produced out-of-fold predictions and supply no single frozen model.

## Compare another classifier

Fitting defaults to scikit-learn's `HistGradientBoostingClassifier`. To compare a random
forest on the same contacts and training folds, pass the estimator to both calls:

```python
from sklearn.ensemble import RandomForestClassifier

forest = RandomForestClassifier(n_estimators=100, random_state=42)
params = CompoundRanker.select_parameters(
    training_rows, inner_splits, mode="contacts", classifier=forest,
    param_grid={"max_depth": [3, 7], "min_samples_leaf": [2, 5]},
)
model = CompoundRanker.fit(training_rows, mode="contacts", classifier=forest, **params)
shortlist = model.rank(assessment_rows)
```

The same interface accepts a `DecisionTreeClassifier`, `BaggingClassifier`,
`AdaBoostClassifier`, or another cloneable scikit-learn classifier with
`predict_proba`. You can also pass a configured estimator directly to `fit`.
Each fit clones the estimator. It supplies balanced sample weights when the estimator's
`fit` method declares `sample_weight`, and otherwise uses the estimator's ordinary fit.
Set the estimator's `random_state` for repeatable comparisons.
