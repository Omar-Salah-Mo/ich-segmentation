# Intracranial Hemorrhage Detection and Segmentation from Brain CT

Full title: *Intracranial Hemorrhage Detection and Segmentation from Brain CT Images Using Image Processing Techniques.*

A multi-window U-Net marks bleeding pixels on CT slices. It is compared with other U-Net variants, a Random Forest and threshold segmentation. Research project only, **not for clinical use**.

## Data (not included)
- **BHSD**: https://huggingface.co/datasets/WuBiao/BHSD (192 scans, 6404 slices, 2368 with bleeding). Download `label_192.zip` and unzip to `bhsd/`.
- **CT-ICH 1.3.1** (external test): https://physionet.org/content/ct-ich/1.3.1/ (75 scans). Restricted licence, so get it from PhysioNet.

Patient-level split (`splits.csv`, seed 42): train/validation/test = 116/38/38 scans.

## Method
Three input channels from HU windows (0, 80), (-20, 180), (-800, 2000), resized to 256x256. U-Net, 30 epochs, AdamW (lr 3e-4), BCE + Dice loss, horizontal flip, threshold 0.5. Dice is measured at 512x512.

## Pre-processing
![Pre-processing steps](results/preprocessing_figure.png)

## Validation samples
Validation scans with the best, median and worst Dice (green = correct, red = missed, blue = false):

![Best, median and worst test scans](samples/results_figure.png)

One slice from the median scan:

![Segmentation example](samples/segmentation_result.png)

## Results

### Segmentation (Dice)
| Model | Validation | Test | Outcome |
|---|---|---|---|
| Threshold segmentation | 0.271 | 0.228 | Baseline |
| Random Forest + D150 | 0.391 | 0.324 | Comparison |
| 2D U-Net (brain window) | 0.563 | 0.502 | Reference |
| 2.5D U-Net (3 adjacent slices) | 0.573 | 0.499 | Not adopted |
| 6-channel U-Net | 0.590 | 0.504 | Not adopted |
| Old mix U-Net | 0.601 | 0.500 | Not adopted |
| **Multi-window U-Net (3 CT windows)** | **0.603** | **0.508** | **Final** |
| ResNet34 U-Net | 0.624 | 0.510 | Not chosen |

Validation only: 5-window 0.590, gamma/Laplacian 0.574, nnU-Net 2D short run 0.5845. No significance test was done.

ResNet34 passed the preset validation rule, but the multi-window model was kept after the test results had been seen.

### Slice level on the test set (%)
1245 slices: 480 with bleeding, 765 without.

| Model | Sensitivity | Specificity | Precision | Accuracy | Balanced acc. |
|---|---|---|---|---|---|
| 2D U-Net | 80.2 | 92.4 | 86.9 | 87.7 | 86.3 |
| 2.5D U-Net | 76.5 | 94.9 | 90.4 | 87.8 | 85.7 |
| 6-channel U-Net | 77.9 | 91.6 | 85.4 | 86.3 | 84.8 |
| Old mix U-Net | 84.0 | 89.8 | 83.8 | 87.6 | 86.9 |
| **Multi-window U-Net** | **85.4** | **87.6** | **81.2** | **86.7** | **86.5** |
| ResNet34 U-Net | 80.4 | 89.9 | 83.4 | 86.3 | 85.2 |

Final model: TP 410, FN 70, FP 95, TN 670.

### Final model across sets (%)
| Set | Sensitivity | Specificity | Precision | Accuracy | Balanced acc. |
|---|---|---|---|---|---|
| Validation | 83.0 | 86.8 | 77.5 | 85.4 | 84.9 |
| BHSD test | 85.4 | 87.6 | 81.2 | 86.7 | 86.5 |
| CT-ICH external | 91.5 | 73.4 | 30.4 | 75.4 | 82.5 |

External test (CT-ICH, no retraining): Dice 0.348. The model raised a detection in 36/36 patients with bleeding and also in 39/39 normal patients.

## Detection-only models (validation, %)
1276 slices. These answer only "does this slice have bleeding?", so they have no Dice.

| Model | Sensitivity | Specificity | Precision | Accuracy | Balanced acc. |
|---|---|---|---|---|---|
| **Multi-window U-Net** | 83.0 | 86.8 | 77.5 | 85.4 | 84.9 |
| CNN-RNN | 77.7 | 81.4 | 69.7 | 80.1 | 79.6 |
| CNN | 75.9 | 78.7 | 66.3 | 77.7 | 77.3 |
| LSTM only | 80.6 | 65.5 | 56.2 | 70.8 | 73.0 |

## Filter comparison
Done with **threshold segmentation** (not the U-Net), 256x256, validation Dice.

| Filter | Dice |
|---|---|
| CLAHE | 0.273 |
| Unsharp masking | 0.261 |
| Non-local means | 0.253 |
| Bilateral | 0.252 |
| No filter | 0.252 |
| Median | 0.240 |
| Gaussian | 0.235 |
| Histogram equalization | 0.222 |

No significance test was done. The final U-Net uses no filter.

## Project layout

The current file map and safe organization notes are documented in
[`docs/PROJECT_MAP.md`](docs/PROJECT_MAP.md). For a categorized guide to the
existing scripts and notebooks, see [`docs/EXPERIMENT_INDEX.md`](docs/EXPERIMENT_INDEX.md).

- `experiments/machine_learning/`: grouped index for Random Forest and XGBoost experiments.
- `experiments/deep_learning/`: U-Net and slice-detection notebooks, grouped together.
- `experiments/classical/`: classical image-processing experiments.
- `results/`: tracked research figures.
- `samples/`: example segmentation visualizations.
- `03_*.py`–`46_*.py`: numbered research and ablation scripts, retained in their original order.
- `src/ich/`: package structure for reusable data, preprocessing, model and metric code.
- `splits.csv`: patient-level split manifest; do not modify.
- `research_log.md`: chronological experiment record; preserve unchanged.

Some experiment scripts still rely on repository-root-relative paths and imports
from the original layout. Run commands from the repository root. The package
migration is in progress; not every experiment has been moved into `src/ich/`.

## Run the project

All commands below should be run from the repository root (the folder containing
`splits.csv` and `requirements.txt`). Activate the virtual environment first.

### 1. Prepare the environment

Requirements: Python 3.10+ is recommended, Git, and enough disk space for the
dataset and model checkpoints. A GPU is recommended for model training.

```bash
git clone https://github.com/Omar-Salah-Mo/ich-segmentation.git
cd ich-segmentation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, create and activate the environment with:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For GPU training, install the PyTorch build that matches your CUDA setup using
the official [PyTorch installation selector](https://pytorch.org/get-started/locally/).
The current requirements file lists `torch`; the correct GPU build depends on
your machine.

### 2. Download the BHSD dataset

Download `label_192.zip` from the
[BHSD dataset page](https://huggingface.co/datasets/WuBiao/BHSD), then extract it
to this structure:

```text
ich-segmentation/
├── bhsd/
│   └── label_192/
│       ├── images/
│       └── ground truths/
├── splits.csv
└── ...
```

Do not rename the image or ground-truth files. Keep the existing `splits.csv`
unchanged. The external CT-ICH dataset is optional and requires separate access
through [PhysioNet](https://physionet.org/content/ct-ich/1.3.1/).

### 3. Run a safe dataset check

```bash
python 03_check_bhsd.py
```

This checks the dataset; it does not train a model. **Do not run
`06_split.py` on this project copy.** That script creates a new `splits.csv`
and is only for creating a split when one does not already exist. The existing
patient-level split is part of the recorded research setup and must be kept.

### 4. Optional: create validation visualizations

The repository does not include the trained checkpoint. If you already have
the existing `unet_mw_best.pt`, place it in the repository root and run:

```bash
python make_samples.py
```

This performs inference on the validation split and saves images under
`samples/`. It does not train the model or evaluate the test split. It needs
the BHSD files, `splits.csv`, and `unet_mw_best.pt`.

## Experiment workflows

The numbered scripts are research experiments, **not one pipeline to run from
03 through 46**. Their navigation indexes are grouped by method:

- [Machine Learning experiments](experiments/machine_learning/README.md)
- [Deep Learning experiments](experiments/deep_learning/README.md)
- [Classical image-processing experiments](experiments/classical/README.md)
- [Full experiment index](docs/EXPERIMENT_INDEX.md)

Some scripts depend on files created by earlier experiments. Run them from the
repository root and read the matching entry in `research_log.md` first.

### A. Machine Learning — Random Forest

These are reproduction steps, not routine setup steps. They can take time and
create cache/output files. Run them only in a separate working copy when
intentionally reproducing the recorded experiment.

1. **`python 17_rf.py`** — runs train-only patient-level cross-validation and
   creates `rf_scan_results.csv` and feature caches under `rf_cache/`.
2. **Optional: `python 18_errors.py`** — reads the cross-validation output and
   creates an error-review figure (`18_errors.png`). This is for inspection;
   it is not a prerequisite for validation.
3. **`python 19_rf_val.py`** — uses the saved cross-validation results to
   evaluate the validation split and writes `val_rf_results.csv`. It stops
   if that output already exists; do not delete the file or bypass the guard.

### B. Machine Learning — XGBoost

`46_xgboost.py` is a separate comparison workflow. It performs train-only
cross-validation and then evaluates validation data; it does not use the test
split. The current `requirements.txt` does not include XGBoost, so install it
separately if you intentionally run this experiment:

```bash
python -m pip install xgboost
python 46_xgboost.py
```

This is an experiment, not a setup or verification command.

### C. Deep Learning

Open these notebooks in Jupyter or Google Colab:

- `experiments/deep_learning/deep_learning_experiments.ipynb` — U-Net
  segmentation experiments.
- `experiments/deep_learning/detection_models.ipynb` — CNN, LSTM and CNN-RNN
  slice-detection experiments.

These notebooks contain separate training and evaluation cells, not a single
safe end-to-end sequence. Read the notebook sections and prerequisites before
running a particular experiment. In Colab, make the dataset and required
checkpoints available in the working directory and select a suitable runtime.

**Do not use “Run all”. Do not execute test-evaluation cells** as part of
installation, setup, or routine verification. Preserve the existing run-once
guards and recorded outputs.

### D. Other classical experiments and reporting scripts

The remaining numbered scripts cover dataset preparation, masks, filters,
thresholding, feature engineering, slice rules, and reporting. They are not
all prerequisites for one another. Consult
[`docs/EXPERIMENT_INDEX.md`](docs/EXPERIMENT_INDEX.md) and
`research_log.md`, then inspect a script's inputs and outputs before running
it. Some scripts can create or overwrite caches, figures, or evaluation files.

### E. Test-set protection

The final test evaluation has already been recorded. Do not run
`python 35_test.py test` again, do not remove its run-once guard, and do not
delete existing test outputs. Do not use test results to select or tune a
model. No test evaluation is required for setup or project organization.

## Troubleshooting

- **File not found:** check that you are in the repository root and that
  `bhsd/label_192/images/`, `bhsd/label_192/ground truths/`, and
  `splits.csv` exist in the expected locations.
- **Checkpoint not found:** make sure `unet_mw_best.pt` is in the repository
  root; it is not downloaded automatically.
- **CUDA out of memory:** changing batch size changes the recorded training
  configuration. Treat any such change as a separate, documented experiment.
- **Missing external dataset:** CT-ICH is optional for the BHSD workflow and
  must be obtained under its own access terms.

## Research and safety notes

This repository is a research project and is **not intended for clinical use**.
Keep patient data, downloaded datasets, model weights, caches and generated
intermediate files out of Git. Do not modify reported metrics, `splits.csv`,
or `research_log.md` during project-organization work.
