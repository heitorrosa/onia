# Exercise: Tabular Churn Baseline

**Syllabus area:** Classical ML / tabular data (IOAI area 5, ONIA eixos 5-6)
**Difficulty:** easy
**Estimated time:** 45 min
**Prerequisite:** basic `pandas` and the sklearn `Pipeline` API.

## Scenario

A telecom operator wants a first churn baseline from a small CRM export.
The table mixes numeric and categorical columns and one numeric column
(`monthly_charges`) has missing values. You must build a leakage-free
train/test split, a preprocessing pipeline, and report the usual
classification metrics.

## Dataset

`data/churn.csv`, 800 rows, generated synthetically (no download):

| Column | Type | Meaning |
|--------|------|---------|
| `tenure` | int | months as a customer |
| `monthly_charges` | float, may be NaN | monthly bill |
| `support_calls` | int | support tickets in the last year |
| `contract` | str: `monthly` / `one_year` / `two_year` | contract type |
| `internet` | str: `dsl` / `fiber` / `none` | internet service |
| `churn` | int 0/1 | target: customer left |

Roughly 41% of rows are positive.

## Tasks

1. **`load_data(path=None)`** - read the CSV. With no path, use
   `data/churn.csv` relative to the exercise root. Return a `DataFrame`.
2. **`split_data(df, test_size=0.3, seed=0)`** - return
   `X_train, X_test, y_train, y_test` using a *stratified* split. `X`
   contains only the feature columns; `y` is `churn`.
3. **`build_pipeline(seed=0)`** - return an unfitted sklearn `Pipeline`:
   - numeric columns: median imputation, then `StandardScaler`
   - categorical columns: most-frequent imputation, then `OneHotEncoder(handle_unknown="ignore")`
   - model: `RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=seed)`
   Use a `ColumnTransformer` for the preprocessing step.
4. **`evaluate(model, X_test, y_test)`** - fit nothing here. Return a dict
   with `accuracy` (float), `roc_auc` (float) and `confusion`
   (a 2x2 nested list with rows/cols ordered `[negative, positive]`).
5. **`fit_evaluate(seed=0)`** - load, split, fit on the training split only,
   and return `evaluate(...)` on the test split.

## Deliverables

- `pipeline.py` with every `TODO` replaced by an implementation.
- Your code must not touch the test split during fitting.

## Grading

Run the checker in this folder:

```bash
python tests/check.py --starter   # checks pipeline.py (fails until all TODOs are filled)
python tests/check.py            # checks solutions/pipeline.py (must pass)
```

The checker verifies shapes, stratification, absence of train/test overlap,
metric thresholds, the confusion-matrix totals, determinism and that the
pipeline tolerates the NaN column.
