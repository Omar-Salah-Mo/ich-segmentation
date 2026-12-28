# Experiments

Experiments are grouped by method:

- [Machine learning](machine_learning/README.md) — Random Forest and XGBoost.
- [Deep learning](deep_learning/README.md) — U-Net and slice-detection neural
  network notebooks.
- [Classical image processing](classical/README.md) — filters, handcrafted
  features, thresholding, slice rules and post-processing.
- [Rejected experiments](rejected/README.md) — approaches retained for
  research history.

Some numbered scripts remain at the repository root because they use
`exec()` to load other scripts and assume root-relative paths such as
`splits.csv`, `bhsd/`, and generated CSV/NPZ files. The category READMEs
provide a grouped index without breaking those execution assumptions.

Run commands from the repository root. Do not rerun recorded test evaluations
or bypass their existing guards.
