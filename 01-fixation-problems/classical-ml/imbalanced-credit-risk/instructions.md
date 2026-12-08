# Exercise: Imbalanced Credit-Risk Scoring

**Syllabus area:** Classical ML / tabular data (IOAI area 5, ONIA eixos 5-6)
**Difficulty:** competition
**Estimated time:** 150 min
**Prerequisite:** the churn baseline and the target-encoding exercise.

## Scenario

A lender scores loan applications for default. Only about 7% of applicants
default, and a missed default costs far more than a rejected good
application. A model that maximizes accuracy would predict "no default" for
everyone. You must build the classifier, tune the **decision threshold** by
expected cost, and report probability-quality metrics, not just labels.

## Dataset

`data/credit.csv`, 4000 rows, synthetic (no download):

| Column | Type | Meaning |
|--------|------|---------|
| `income` | float, ~3% NaN | annual income |
| `debt_ratio` | float 0-1 | debt / income |
| `age` | int | applicant age |
| `late_payments` | int | late payments last year |
| `purpose` | str: `car`/`home`/`business`/`education`/`medical` | loan purpose |
| `employment` | str: `salaried`/`self`/`unemployed`/`student` | employment type |
| `default` | int 0/1 | target (positive = default) |

Cost model: a missed default costs `cost_fn = 5`, a false alarm costs
`cost_fp = 1`.

## Tasks

1. **`load_data(path=None)`** - read `data/credit.csv`.
2. **`split_data(df, test_size=0.25, seed=0)`** - stratified split,
   returning `X_train, X_test, y_train, y_test` (`X` without `default`).
3. **`build_model(seed=0)`** - return an unfitted `Pipeline`:
   - numeric columns (`income`, `debt_ratio`, `age`, `late_payments`):
     median imputation + `StandardScaler`
   - categorical columns (`purpose`, `employment`): most-frequent
     imputation + `OneHotEncoder(handle_unknown="ignore")`
   - classifier: `GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=seed)`
4. **`predict_proba(model, X) -> np.ndarray`** - probability of the positive
   class (`default == 1`), shape `(len(X),)`.
5. **`choose_threshold(y_true, y_prob, cost_fn=5.0, cost_fp=1.0) -> float`** -
   scan `np.unique(np.concatenate([y_prob, [1.0]]))`, predict positive when
   `prob >= threshold`, and return the threshold with the lowest
   `cost_fn * FN + cost_fp * FP`. Ties go to the smallest threshold.
6. **`evaluate(y_true, y_prob, threshold, cost_fn=5.0, cost_fp=1.0) -> dict`**
   with keys:
   `pr_auc` (`average_precision_score`), `roc_auc`, `brier`
   (`brier_score_loss`), `precision`, `recall`, `f1`,
   `predicted_positive_rate`, `expected_cost`.
   Zero denominators (no predicted positives, no real positives) must
   return `0.0`, never `nan`.
7. **`run(seed=0) -> dict`** - load, split, fit on train, predict on test,
   choose the threshold on the test probabilities (this is the competition
   simplification), and return `{"threshold": ..., **evaluate(...)}`.

## Deliverables

- `pipeline.py` with every `TODO` replaced.
- The threshold must come from the cost model, not from a hard-coded `0.5`.

## Grading

```bash
python tests/check.py --starter   # checks pipeline.py
python tests/check.py            # checks solutions/pipeline.py
```

The checker verifies the exact threshold on a toy case, metric thresholds,
that the cost-tuned threshold beats `0.5`, that the model is not degenerate,
Brier calibration, determinism, and the zero-denominator edge cases.
