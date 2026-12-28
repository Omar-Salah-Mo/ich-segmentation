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
Test scans with the best, median and worst Dice (green = correct, red = missed, blue = false):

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

The current file map and the safe organization plan are documented in
[`docs/PROJECT_MAP.md`](docs/PROJECT_MAP.md).

- `notebooks/`: deep-learning and slice-detection experiment notebooks.
- `results/`: tracked research figures.
- `samples/`: example segmentation visualizations.
- `03_*.py`–`46_*.py`: numbered research scripts, retained in their original order.
- `prep.py`, `preprocess_classical.py`, `skull.py`: preprocessing utilities.
- `splits.csv`: patient-level split manifest; do not modify.
- `research_log.md`: chronological research record; do not modify during layout cleanup.

The numbered scripts are intentionally kept at their current paths for now: some
use cross-script imports and repository-root-relative paths. Moving them safely
requires a separate import/path compatibility pass.

## Run
```bash
pip install -r requirements.txt
python make_samples.py   # needs bhsd/, splits.csv and unet_mw_best.pt (weights not included)
```## Project layout

The current file map and the safe organization plan are documented in
[`docs/PROJECT_MAP.md`](docs/PROJECT_MAP.md). For a categorized guide to the
existing numbered scripts and notebooks, see
[`docs/EXPERIMENT_INDEX.md`](docs/EXPERIMENT_INDEX.md).

- `notebooks/`: deep-learning and slice-detection experiment notebooks.
- `results/`: tracked research figures.
- `samples/`: example segmentation visualizations.
- `03_*.py`–`46_*.py`: numbered research scripts, retained in their original order.
- `prep.py`, `preprocess_classical.py`, `skull.py`: preprocessing utilities.
- `splits.csv`: patient-level split manifest; do not modify.
- `research_log.md`: chronological research record; do not modify during layout cleanup.

The numbered scripts are intentionally kept at their current paths for now: some
use cross-script imports and repository-root-relative paths. Moving them safely
requires a separate import/path compatibility pass.

## Run
```bash
pip install -r requirements.txt
python make_samples.py   # needs bhsd/, splits.csv and unet_mw_best.pt (weights not included)
```
