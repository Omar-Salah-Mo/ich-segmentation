# Experiment index

This index groups the existing experiment files for navigation. Filenames and code
remain unchanged in this layout-only pass; the grouping below is descriptive, not
an execution order or a recommendation to rerun anything.

## Dataset and preprocessing
- `03_check_bhsd.py` — BHSD dataset checks.
- `04_audit.py`, `05_check.py`, `06_split.py` — audit/check/split utilities.
- `07_brain_mask.py`, `08_test_mask.py`, `09_skull_v3.py` — brain and skull masks.
- `10_review.py`, `11_val.py` — review and validation scripts.
- `prep.py`, `preprocess_classical.py`, `skull.py` — preprocessing helpers.

## Classical segmentation and Random Forest
- `12_filters.py`, `13_post.py`, `14_diagnose.py`, `15_labels.py`, `16_label_examples.py`.
- `17_rf.py` — Random Forest experiment.
- `18_errors.py` — error review.
- `19_rf_val.py` — Random Forest validation.
- `20_figure.py` — figure generation.

## Slice-level detection and post-processing
- `22_slice_detect.py` — slice-level detection.
- `23_area_threshold.py` — area-threshold experiment.
- `24_best_slice.py` — best-slice analysis.
- `25_wrong_slices.py` — wrong-slice analysis.
- `26_slice_fill.py`, `27_bottom_fill.py`, `28_top_distance.py`, `29_effect.py` — slice filtering/post-processing experiments.
- `30_val_metrics.py`, `31_box_check.py`, `32_texture_look.py`, `33_texture_rule.py`, `34_propagation.py` — validation metrics and additional mask-rule experiments.
- `35_test.py` — recorded test evaluation entry point. Do not rerun as part of cleanup.
- `36_figure_test.py`, `37_show.py` — test-result visualization.

## Later feature experiments and pipeline
- `38_log_feature.py`, `39_aniso_feature.py`, `40_rest_features.py`, `41_mix_features.py`, `42_resplit.py`, `43_hysteresis.py`, `44_pipeline_figure.py`, `45_pipeline_full.py`, `46_xgboost.py`.
- `compare_filters.py` — filter comparison.
- `result.py`, `test.py` — reporting/evaluation helpers; inspect before running.
- `make_samples.py` — creates example visualizations.

## Deep-learning notebooks
- `notebooks/deep_learning_experiments.ipynb` — U-Net experiments.
- `notebooks/detection_models.ipynb` — slice-detection models.

## Experiment disposition

Consult `research_log.md` for the recorded decisions and rejected approaches. This
index intentionally does not duplicate or reinterpret its reported metrics.
