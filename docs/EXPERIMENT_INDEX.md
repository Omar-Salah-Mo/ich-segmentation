# Experiment index

Experiments are grouped by method below. The numbered scripts that depend on
repository-root imports or paths remain at the root for compatibility; their
category indexes live under `experiments/`.

## Machine learning
See [experiments/machine_learning](../experiments/machine_learning/README.md):
- `17_rf.py` — Random Forest training and cross-validation.
- `18_errors.py` — Random Forest error analysis.
- `19_rf_val.py` — Random Forest validation.
- `46_xgboost.py` — XGBoost comparison.

## Deep learning
The notebooks are grouped under [experiments/deep_learning](../experiments/deep_learning/):
- `deep_learning_experiments.ipynb` — U-Net segmentation experiments.
- `detection_models.ipynb` — CNN, LSTM and CNN-RNN slice-detection experiments.

## Classical image processing and segmentation
See [experiments/classical](../experiments/classical/README.md). Related scripts
include:
- `03_check_bhsd.py` through `16_label_examples.py` — dataset checks,
  preprocessing, masks, filters and labeling.
- `20_figure.py`, `22_slice_detect.py` through `45_pipeline_full.py` —
  slice-level rules, feature engineering, post-processing and pipeline
  experiments.
- `compare_filters.py` — filter comparison.
- `prep.py`, `preprocess_classical.py`, `skull.py` — preprocessing helpers.

## Evaluation and reporting
- `35_test.py` — recorded test-evaluation entry point. Do not rerun as part of
  cleanup or routine verification.
- `36_figure_test.py`, `37_show.py`, `result.py`, `test.py` — reporting
  and visualization helpers; inspect before running.
- `make_samples.py` — creates example visualizations using the existing model.

## Experiment disposition

Consult `research_log.md` for recorded decisions and rejected approaches.
This index does not reinterpret or change reported metrics.
