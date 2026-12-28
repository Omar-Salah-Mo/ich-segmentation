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

### 1. Requirements

- Python 3.10 or newer is recommended.
- Git.
- A GPU is recommended for model training. The sample-generation script can use
  CPU, but it will be slower.
- Enough disk space for the BHSD dataset and model checkpoints.

### 2. Clone the repository

```bash
git clone https://github.com/Omar-Salah-Mo/ich-segmentation.git
cd ich-segmentation
```

To use the organization branch that contains this updated guide:

```bash
git checkout refactor/project-organization
```

### 3. Create a virtual environment

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Windows PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 4. Install Python dependencies

```bash
python -m pip install -r requirements.txt
```

For GPU training, install the PyTorch build that matches your CUDA setup by
following the official [PyTorch installation selector](https://pytorch.org/get-started/locally/).
The current requirements file lists `torch`; the appropriate GPU build depends
on your machine.

### 5. Download and arrange the BHSD dataset

Download `label_192.zip` from the
[BHSD dataset page](https://huggingface.co/datasets/WuBiao/BHSD), then extract it
so that the repository has this exact structure:

```text
ich-segmentation/
├── bhsd/
│   └── label_192/
│       ├── images/
│       └── ground truths/
├── splits.csv
└── ...
```

Do not rename the image or ground-truth files. The scripts expect the paths
shown above and use the existing patient-level split manifest in `splits.csv`.
Do not regenerate or edit that split file.

The external CT-ICH dataset is optional and is subject to its
[PhysioNet access and data-use requirements](https://physionet.org/content/ct-ich/1.3.1/).
It is not required for the validation-sample visualization described below.

### 6. Generate validation examples (inference only)

The repository does not include the trained checkpoint. Place the existing
`unet_mw_best.pt` checkpoint in the repository root. Then run:

```bash
python make_samples.py
```

This script loads the multi-window U-Net checkpoint, predicts on the validation
split, prints the mean validation Dice for a consistency check, and saves
visualizations under `samples/`. It does not train the model and does not
evaluate the test split. It requires the BHSD files, `splits.csv`, and
`unet_mw_best.pt`.

### 7. Open the research notebooks

Open the notebooks in Jupyter or Google Colab:

- `experiments/deep_learning/deep_learning_experiments.ipynb`
- `experiments/deep_learning/detection_models.ipynb`

In Colab, upload or clone the repository, make the BHSD files and required
checkpoints available in the working directory, and select a GPU runtime when
training. Follow the notebook cells in their documented experiment order.

**Important:** these notebooks contain cells that train models and cells that
read the test split. Do not use “Run all”. Do not execute any test-evaluation
cell if the one-time test evaluation has already been performed. Preserve the
existing run-once guards and recorded outputs.

### 8. Running the numbered research scripts

The numbered Python files are individual research experiments, not a single
pipeline entry point. The Random Forest and XGBoost experiments are indexed
under `experiments/machine_learning/`; the deep-learning notebooks are grouped
under `experiments/deep_learning/`. Some scripts depend on outputs produced by earlier
experiments (for example cached features or CSV/NPZ files). Read the script and
the experiment index before running it. Run commands from the repository root.

In particular, `35_test.py` accepts `val` or `test`; the `test` option is
guarded as a one-time evaluation. Do not run it with `test` as part of setup,
installation, or routine verification. Do not delete its guard or existing
test outputs to force another run.

### Troubleshooting

- **File not found:** check that you are in the repository root and that
  `bhsd/label_192/images/`, `bhsd/label_192/ground truths/`, and `splits.csv`
  exist in the expected locations.
- **Checkpoint not found:** make sure `unet_mw_best.pt` is in the repository
  root; it is not downloaded automatically by the sample script.
- **CUDA out-of-memory:** use a smaller batch size only in a separate,
  explicitly documented experiment; changing it will no longer reproduce the
  original training configuration.
- **Missing external dataset:** CT-ICH is optional for the BHSD workflow and
  must be obtained under its own access terms.

## Research and safety notes

This repository is a research project and is **not intended for clinical use**.
Keep patient data, downloaded datasets, model weights, caches and generated
intermediate files out of Git. Do not modify reported metrics, `splits.csv`,
or `research_log.md` during project-organization work.


## Run guide: what to run, and in which order

Run commands from the repository root (the folder containing `splits.csv` and
`requirements.txt`). Activate the virtual environment created above first.

### A. First-time, non-training check

1. Confirm that the dataset is in the folder layout shown above.
2. Check the dataset files and image/mask shapes:

   ```bash
   python 03_check_bhsd.py
   ```

   This is a read-only dataset check. It does not train a model or create a
   patient split.

3. To create the example validation visualizations, put the existing
   `unet_mw_best.pt` checkpoint in the repository root and run:

   ```bash
   python make_samples.py
   ```

   This is inference on the validation split only. It writes example images
   under `samples/`; it does not train or evaluate the test split. The
   checkpoint is not included in the repository.

### B. Understand the numbered experiments before running them

The numbered scripts are a research history, **not one program that should be
run from 03 to 46 in sequence**. Some scripts depend on files created by
earlier experiments, and some create outputs that are intentionally protected
by run-once checks. Read the matching section in
[`docs/EXPERIMENT_INDEX.md`](docs/EXPERIMENT_INDEX.md) and
[`research_log.md`](research_log.md) before running an experiment.

The broad groups are:

| Stage | Files | What they are for |
|---|---|---|
| Dataset inspection and split preparation | `03_check_bhsd.py`–`06_split.py` | Inspect the dataset and create the patient split. |
| Brain/skull masks and validation | `07_brain_mask.py`–`11_val.py` | Develop and inspect preprocessing and masks. |
| Classical image-processing experiments | `12_filters.py`–`16_label_examples.py`, then `20_figure.py` and `22_slice_detect.py`–`45_pipeline_full.py` | Filter, threshold, feature, slice-rule and pipeline experiments. |
| Random Forest | `17_rf.py`, `18_errors.py`, `19_rf_val.py` | Train/CV, inspect errors, then validation. |
| XGBoost | `46_xgboost.py` | Separate train-CV and validation comparison. |
| Deep Learning | `experiments/deep_learning/*.ipynb` | U-Net segmentation and CNN/LSTM/CNN-RNN experiments. |
| Final test evaluation and reporting | `35_test.py`, `36_figure_test.py`, `37_show.py`, `result.py`, `test.py` | Final evaluation and result visualization; inspect each script first. |

### C. Random Forest workflow (reproduction only)

If you are deliberately reproducing the recorded Random Forest experiment in a
fresh, separate working copy, the intended dependency order is:

1. `python 17_rf.py` — performs train-only patient-level cross-validation and
   writes `rf_scan_results.csv` plus feature cache files.
2. `python 18_errors.py` — reads `rf_scan_results.csv` and creates an error
   review figure.
3. `python 19_rf_val.py` — performs the recorded validation run and writes
   `val_rf_results.csv`.

These are research runs, not setup commands. They can take time and create
artifacts. The validation script stops if its output already exists. Do not
delete existing outputs or guards to force a rerun. The XGBoost script
(`python 46_xgboost.py`) is a separate comparison workflow; it also trains
models and evaluates validation data.

### D. Deep-learning notebooks

Open the notebooks in Jupyter or Google Colab, then follow the experiment
sections and their prerequisites:

- `experiments/deep_learning/deep_learning_experiments.ipynb`
- `experiments/deep_learning/detection_models.ipynb`

They contain separate training and evaluation cells, not a single safe
"Run all" workflow. Run only the cells needed for a clearly identified
experiment. **Do not execute test-evaluation cells** as part of setup or
routine verification.

### E. Test-set protection

The final test evaluation was already recorded in `research_log.md`. Do not
run `python 35_test.py test` again, do not remove its run-once guard, and do
not delete existing test outputs. Do not use test results to select or tune a
model. For project setup and organization, no test evaluation is required.

### F. Before running any other numbered script

Check its inputs and outputs in the script itself, confirm that the required
earlier artifacts exist, and read the corresponding research-log entry. A
script may overwrite a figure/cache or perform another training/validation
run. There is no universal command that safely executes every numbered file
in order.
