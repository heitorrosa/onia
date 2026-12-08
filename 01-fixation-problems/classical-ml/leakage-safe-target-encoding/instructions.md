# Exercise: Leakage-Safe Target Encoding

**Syllabus area:** Classical ML / tabular data (IOAI area 5, ONIA eixos 5-6)
**Difficulty:** medium
**Estimated time:** 90 min
**Prerequisite:** `Leakage-Safe Target Encoding` builds on the churn baseline.

## Scenario

A marketing team has a conversion table with one high-cardinality
categorical column (`city`, >100 levels). One-hot encoding wastes columns and
target encoding computed on the whole table leaks the label into every row.
You must implement *smoothed* target encoding and compute it **out-of-fold**
so a row never sees its own target.

## Dataset

`data/conversion.csv`, 2400 rows, synthetic (no download):

| Column | Type | Meaning |
|--------|------|---------|
| `city` | str, >100 levels | user city (high cardinality) |
| `age` | int | user age |
| `spend` | float | last-month spend |
| `region` | str: `north`/`south`/`east`/`west` | coarse region |
| `converted` | int 0/1 | target |

About 36% of rows are positive.

## Tasks

1. **`load_data(path=None)`** - read `data/conversion.csv` (default) into a
   `DataFrame`.
2. **`smoothed_target_encode(df, y, col, m=10.0) -> dict[str, float]`** -
   return one encoded value per category:
   `(n_c * mean_c + m * prior) / (n_c + m)` where `prior` is the global mean
   of `y`, `n_c` the count of the category and `mean_c` its target mean.
   Categories absent from `df` are absent from the dict.
3. **`apply_encoding(mapping, prior, values) -> np.ndarray`** - map every
   value through `mapping`; unseen values get `prior`. Return a float array.
4. **`oof_encode(df, y, col, n_splits=5, seed=0, m=10.0) -> np.ndarray`** -
   with `KFold(n_splits=n_splits, shuffle=True, random_state=seed)`, for each
   fold build the mapping on the *training* part only (prior from that part
   too) and encode the validation rows. Return an array aligned with `df`
   (same length and row order).
5. **`cross_val_auc(df, y, n_splits=5, seed=0, m=10.0) -> float`** - per fold
   encode `city` out-of-fold, then fit a `LogisticRegression` on
   `[age, spend, city_enc]` + one-hot `region`, predict probabilities on the
   validation fold, and return the ROC-AUC over all out-of-fold
   probabilities.
6. **`one_hot_auc(df, y, n_splits=5, seed=0) -> float`** - the same cross
   validation but with `OneHotEncoder(handle_unknown="ignore")` on
   `[city, region]` plus scaling on `[age, spend]`.

## Deliverables

- `pipeline.py` with every `TODO` replaced.
- No target from a validation row may enter that row's encoding.

## Grading

```bash
python tests/check.py --starter   # checks pipeline.py
python tests/check.py            # checks solutions/pipeline.py
```

The checker verifies the smoothing formula on a toy frame, unseen-category
fallback, that each fold's encoding equals a mapping rebuilt from the other
folds, AUC thresholds, target encoding staying competitive with one-hot,
determinism and edge cases (constant column, huge `m`).
