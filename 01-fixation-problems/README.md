# 01 - Fixation Problems

Scoped, self-gradable implementation exercises for syllabus contents.
Each exercise targets one content area and one concrete skill, ships its own
small dataset, a starter with typed TODOs, a reference solution and a plain
python checker. There is more than one exercise per content so a topic can
be drilled from easy to competition grade.

No downloads: every dataset is either a small committed CSV or a
deterministic generator script.

## Exercise template

An exercise lives in `<area>/<exercise>/` and must contain:

| Path | Contract |
|------|----------|
| `instructions.md` | Scenario, dataset description, numbered tasks, deliverables and the grading command. Self-contained. |
| `data/` | A small real CSV (or a deterministic generator). Committed, no network. |
| `pipeline.py` | Starter: typed signatures, docstrings and `TODO` comments; every task raises `NotImplementedError`. |
| `solutions/pipeline.py` | Reference implementation with the same public API. |
| `tests/check.py` | Plain-python assertions, no `pytest` dependency. Runnable as `python tests/check.py`. |
| `meta.json` | Syllabus area, topic, difficulty, estimated minutes, prerequisites, libraries. |

### Checker convention

`tests/check.py` resolves which pipeline to grade:

```bash
python tests/check.py            # grades solutions/pipeline.py (must pass)
python tests/check.py --starter  # grades pipeline.py (must fail while TODOs remain)
```

Exit code 0 means pass, non-zero means fail. Checkers assert on shapes,
metric thresholds, exact formulas, determinism, no train/test leakage and
at least one edge case.

### meta.json

```json
{
  "area": "classical-ml",
  "syllabus": {"ioai": 5, "onia_eixo": "5-6", "topic": "..."},
  "difficulty": "easy | medium | competition",
  "estimated_minutes": 45,
  "prerequisites": ["..."],
  "libraries": ["numpy", "pandas", "scikit-learn"]
}
```

Only libraries actually installed in the environment may be listed.

## IOAI area map

Working map of the five IOAI syllabus areas to folders (the official
syllabus PDF is linked from the repository root README):

| # | IOAI area | Folder | ONIA eixo | Status |
|---|-----------|--------|-----------|--------|
| 1 | Python, data handling and scientific computing | `python-data/` | 1-2 | to fill |
| 2 | Classical machine learning, model selection and evaluation | `classical-ml/` | 5-6 | **3 exercises implemented** |
| 3 | Deep learning: tensors, autograd, training and architectures | `deep-learning/` | 7-9 | to fill |
| 4 | Applied domains: computer vision, NLP, audio, multimodal | `applied-domains/` | 10-12 | to fill |
| 5 | Reinforcement learning and agents | `reinforcement-learning/` | 13-14 | to fill |

The ONIA column is provisional; confirm the eixo names against the current
ONIA syllabus before relying on them.

## Implemented exercises

### `classical-ml/` (IOAI area 2, ONIA eixos 5-6)

| Exercise | Difficulty | Minutes | Topic |
|----------|------------|---------|-------|
| `tabular-churn-baseline` | easy | 45 | pandas loading, stratified split, `ColumnTransformer`, imputation, classification metrics |
| `leakage-safe-target-encoding` | medium | 90 | smoothed target encoding, out-of-fold cross-validation, leakage detection |
| `imbalanced-credit-risk` | competition | 150 | imbalanced classification, PR-AUC, Brier calibration, cost-sensitive threshold |

Run all three reference solutions:

```bash
python 01-fixation-problems/classical-ml/tabular-churn-baseline/tests/check.py
python 01-fixation-problems/classical-ml/leakage-safe-target-encoding/tests/check.py
python 01-fixation-problems/classical-ml/imbalanced-credit-risk/tests/check.py
```

## Adding an exercise

1. Pick the area folder and a skill not already covered there.
2. Write `instructions.md` first; keep it gradable and self-contained.
3. Commit the data (small CSV) or a deterministic generator.
4. Write `pipeline.py` with typed TODOs, then `solutions/pipeline.py`.
5. Write `tests/check.py` with the `--starter` convention and at least one
   edge case.
6. Fill `meta.json`.
7. Verify: solution checker exits 0, starter checker exits non-zero.
