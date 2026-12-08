# 01 - Fixation Problems

Short, self-checking mechanics katas to rebuild the PyTorch / sklearn /
Python-data muscle memory needed before real IOAI simulations. Two katas
per syllabus group, 28 in total.

Each kata lives in `<group>/<kata>/`:

- `kata.py` - docstring with the concept and syllabus reference, a stub
  body with `TODO`, and a `if __name__ == "__main__":` self-check block.
- `solutions/kata.py` - the reference implementation with the same check.

The stub fails and the solution passes. Run everything with:

```bash
python 01-fixation-problems/run_all.py
```

`run_all.py` executes every `solutions/kata.py` as `__main__`, prints one
`PASS <group>/<kata>` line per kata and exits non-zero on any failure.

## Index

| Kata | Concept | Syllabus area | Prerequisite |
|------|---------|---------------|--------------|
| `python-data/numpy-broadcast` | Column standardization with keepdims broadcasting | Python & data (numpy) | none |
| `python-data/pandas-matplotlib` | GroupBy means and bar-chart heights | Python & data (pandas, matplotlib) | none |
| `sklearn-api/split-pipeline` | Train/test split + scaler/classifier Pipeline | Classical ML (sklearn API) | numpy-broadcast |
| `sklearn-api/grid-search` | GridSearchCV over tree depth | Classical ML (model selection) | split-pipeline |
| `metrics-eval/prf-confusion` | Precision/recall/F1 from a confusion matrix | Evaluation (classification) | none |
| `metrics-eval/roc-auc` | ROC-AUC by pairwise ranking | Evaluation (ranking) | prf-confusion |
| `pytorch-tensors/broadcast-shape` | Row normalization and multi-head reshape | Deep learning (tensors) | none |
| `pytorch-tensors/mask-index` | Boolean masks and scatter one-hot | Deep learning (tensors) | broadcast-shape |
| `autograd/manual-gradient` | Hand gradient vs autograd | Deep learning (autograd) | pytorch-tensors |
| `autograd/backward-chain` | Chain rule through a tiny graph | Deep learning (autograd) | manual-gradient |
| `nn-module/linear-module` | A Linear layer as nn.Module | Deep learning (nn.Module) | autograd |
| `nn-module/sequential-mlp` | Sequential MLP + parameter count | Deep learning (nn.Module) | linear-module |
| `training-loop/sgd-fit` | Manual SGD for linear regression | Deep learning (training) | autograd |
| `training-loop/early-stop` | Early stopping on a loss curve | Deep learning (training) | sgd-fit |
| `dataloader-augment/dataloader-batches` | TensorDataset + DataLoader batching | Deep learning (data pipeline) | pytorch-tensors |
| `dataloader-augment/seeded-augment` | Reproducible random flip | Deep learning (augmentation) | dataloader-batches |
| `gpu-device/device-agnostic` | Pick device and move tensors | Deep learning (devices) | pytorch-tensors |
| `gpu-device/tensor-roundtrip` | Dtype and device round-trips | Deep learning (devices) | device-agnostic |
| `optimizers-schedulers/optimizer-step` | One SGD vs Adam step | Deep learning (optimizers) | training-loop |
| `optimizers-schedulers/steplr-schedule` | StepLR learning-rate history | Deep learning (schedulers) | optimizer-step |
| `cv-pipeline/conv-shape` | Conv2d output-shape arithmetic | Computer vision (CNN) | pytorch-tensors |
| `cv-pipeline/hwc-to-chw` | HWC uint8 to normalized CHW | Computer vision (preprocessing) | none |
| `nlp-pipeline/vocab-encode` | Vocabulary build and encode/decode | NLP (tokenization) | python-data |
| `nlp-pipeline/pad-mask` | Padding and attention masks | NLP (batching) | vocab-encode |
| `audio-pipeline/frame-signal` | Overlapping framing | Audio (features) | python-data |
| `audio-pipeline/fft-peak` | Dominant frequency via FFT | Audio (spectral) | frame-signal |
| `rl-basics/epsilon-greedy` | Epsilon-greedy action choice | Reinforcement learning | python-data |
| `rl-basics/q-update` | Q-learning update + greedy policy | Reinforcement learning | epsilon-greedy |
