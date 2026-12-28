import csv

import numpy as np
from scipy import ndimage as ndi

from prep import load_mask
from skull import masks

FILTERS = {
    "none": lambda x: x,
    "median3": lambda x: ndi.median_filter(x, size=(3, 3, 1)),
    "median5": lambda x: ndi.median_filter(x, size=(5, 5, 1)),
    "gauss1": lambda x: ndi.gaussian_filter(x, sigma=(1, 1, 0)),
}
T = np.arange(30, 81)   # lower thresholds in HU
UPPER = 100             # assumed upper limit for blood


def counts(values):
    """For each t in T: number of voxels with t <= HU <= UPPER."""
    v = np.rint(values).astype(int)
    h = np.bincount(v[(v >= 0) & (v <= UPPER)], minlength=UPPER + 1)
    return h[::-1].cumsum()[::-1][T]


with open("splits.csv") as f:
    train = [r["file"] for r in csv.DictReader(f) if r["split"] == "train"]

res = {k: [] for k in FILTERS}
for i, name in enumerate(train, 1):
    hu, _, mask, _ = masks(name)
    gt = load_mask(name)
    total = gt.sum()
    for k, filt in FILTERS.items():
        img = filt(hu)
        res[k].append((counts(img[mask & gt]), counts(img[mask]), total))
    print(f"{i}/{len(train)}", end="\r", flush=True)

with open("filter_results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["filter", "best_threshold", "mean_dice", "median_dice", "overall_dice"])
    for k, rows in res.items():
        tp = np.array([r[0] for r in rows], dtype=float)
        pred = np.array([r[1] for r in rows], dtype=float)
        total = np.array([r[2] for r in rows], dtype=float)[:, None]
        dice = 2 * tp / np.maximum(pred + total, 1)
        j = int(dice.mean(axis=0).argmax())
        overall = 2 * tp[:, j].sum() / (pred[:, j].sum() + total.sum())
        row = [k, T[j], round(dice[:, j].mean(), 4), round(np.median(dice[:, j]), 4), round(overall, 4)]
        w.writerow(row)
        print(f"{k:8s} t={row[1]} HU | mean Dice {row[2]} | median {row[3]} | overall {row[4]}")