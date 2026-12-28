# Experiments

The experiment scripts are indexed in [`../docs/EXPERIMENT_INDEX.md`](../docs/EXPERIMENT_INDEX.md).
They remain at the repository root for now because several scripts load
`17_rf.py` using `exec(Path("17_rf.py")...)` and use root-relative paths such as
`splits.csv`, `bhsd/`, and generated CSV/NPZ files.

Planned organization:
- `classical/`: classical segmentation and Random Forest experiments.
- `deep_learning/`: U-Net and related notebook experiments.
- `rejected/`: rejected/abandoned experiments, retained with their history.

Do not move or rerun scripts until their path assumptions and test-set guards
have been reviewed.
