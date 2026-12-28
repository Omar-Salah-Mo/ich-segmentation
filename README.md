# Intracranial Hemorrhage Detection and Segmentation from Brain CT

Full title: *Intracranial Hemorrhage Detection and Segmentation from Brain CT Images Using Image Processing Techniques.*

A multi-window U-Net marks bleeding pixels on CT slices. It is compared with other U-Net variants, a Random Forest and threshold segmentation. Research project only, **not for clinical use**.

## Data (not included)
- **BHSD**: https://huggingface.co/datasets/WuBiao/BHSD (192 scans, 6404 slices, 2368 with bleeding). Download `label_192.zip` and unzip to `bhsd/`.
- **CT-ICH 1.3.1** (external test): https://physionet.org/content/ct-ich/1.3.1/ (75 scans). Restricted licence, so get it from PhysioNet.

Patient-level split (`splits.csv`, seed 42): train/validation/test = 116/38/38 scans.

## Method
Three input channels from HU windows (0, 80), (-20, 180), (-800, 2000), resized to 256x256. U-Net, 30 epochs, AdamW (lr 3e-4), BCE + Dice loss, horizontal flip, threshold 0.5. Dice is measured at 512x512.

## Results
| Model | Val Dice | Test Dice |
|---|---|---|
| Threshold segmentation | 0.271 | 0.228 |
| Random Forest + D150 | 0.391 | 0.324 |
| 2D U-Net | 0.563 | 0.502 |
| 2.5D U-Net | 0.573 | 0.499 |
| **Multi-window U-Net (final)** | **0.603** | **0.508** |

Test slices: sensitivity 85.4%, specificity 87.6%, precision 81.2%.

External test (CT-ICH, no retraining): Dice 0.348, sensitivity 91.5%, specificity 73.4%, precision 30.4%. The model raised a detection in 36/36 patients with bleeding and also in 39/39 normal patients.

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

## Files
- `notebooks/deep_learning_experiments.ipynb`: U-Net training and testing (Google Colab, T4 GPU). A record of the experiments, so do not use "Run all".
- `make_samples.py`: saves validation sample images to `samples/`.
- `*.py`: image processing, Random Forest and filter comparison scripts.
- `splits.csv`: the data split.

## Run
```bash
pip install -r requirements.txt
python make_samples.py   # needs bhsd/, splits.csv and unet_mw_best.pt (weights not included)
```
