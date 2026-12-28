# Machine-learning experiments

The repository's explicit machine-learning model experiments are:

- [Random Forest training and cross-validation](../../17_rf.py)
- [Random Forest error analysis](../../18_errors.py)
- [Random Forest validation](../../19_rf_val.py)
- [XGBoost comparison](../../46_xgboost.py)

These scripts currently remain at the repository root because they share code
through `exec()`, import root-level preprocessing modules, and expect paths
such as `splits.csv`, `bhsd/`, and generated artifacts relative to the
repository root. This folder is the single navigation point for the ML group;
moving the executable scripts will require a separate path/import migration.

Run commands from the repository root. Read each script and
`research_log.md` before running anything. In particular, do not rerun
previously recorded evaluations or bypass existing guards.
