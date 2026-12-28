import csv

import numpy as np
from scipy import ndimage as ndi

from prep import load_mask
from skull import masks

T, E, MIN_ML = 49, 6, 0.5      # best train setting so far

with open("splits.csv") as f:
    train = [r for r in csv.DictReader(f) if r["split"] == "train"]

names = ["outside skull mask", "HU below threshold", "HU above 100",
         "removed by erosion", "removed by min size", "found"]
lost, dices = [], []
for i, r in enumerate(train, 1):
    hu, _, mask, zooms = masks(r["file"])
    gt = load_mask(r["file"])
    img = ndi.gaussian_filter(hu, sigma=(1, 1, 0))
    core = ndi.binary_erosion(mask, structure=np.ones((3, 3, 1)), iterations=E)
    lab, n = ndi.label(core & (img >= T) & (img <= 100))
    size = np.bincount(lab.ravel(), minlength=n + 1) * np.prod(zooms) / 1000
    keep = size >= MIN_ML
    keep[0] = False
    pred = keep[lab]

    left = gt.copy()
    parts = []
    for cond in (~mask, img < T, img > 100, ~core, ~pred):
        hit = left & cond
        parts.append(hit.sum())
        left &= ~hit
    parts.append(left.sum())
    lost.append(np.array(parts) / gt.sum())
    dices.append((float(r["bleed_ml"]), 2 * (pred & gt).sum() / (pred.sum() + gt.sum())))
    print(f"{i}/{len(train)}", end="\r", flush=True)

print("\nWhere the true bleed goes (mean over scans):")
for name, v in zip(names, np.mean(lost, axis=0)):
    print(f"  {name:22s} {100 * v:5.1f}%")

print("Dice by bleed size:")
for label, lo, hi in (("< 10 ml", 0, 10), ("10-30 ml", 10, 30), ("> 30 ml", 30, 1e9)):
    d = [x for ml, x in dices if lo <= ml < hi]
    if d:
        print(f"  {label:9s} n={len(d):3d} mean Dice {np.mean(d):.3f}")