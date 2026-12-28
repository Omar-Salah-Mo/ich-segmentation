import csv
from itertools import product

import numpy as np
from scipy import ndimage as ndi

from prep import load_mask
from skull import masks

THRESHOLDS = [45, 49, 53, 57]
EROSIONS = [0, 2, 4, 6]        # pixels, in-plane (about 0.49 mm each)
MIN_ML = [0, 0.1, 0.5, 1.0]

with open("splits.csv") as f:
    train = [r["file"] for r in csv.DictReader(f) if r["split"] == "train"]

res = {key: [] for key in product(EROSIONS, THRESHOLDS, MIN_ML)}
for i, name in enumerate(train, 1):
    hu, _, mask, zooms = masks(name)
    gt = load_mask(name)
    total = gt.sum()
    vox = np.prod(zooms) / 1000
    img = ndi.gaussian_filter(hu, sigma=(1, 1, 0))
    box = ndi.find_objects(mask.astype(np.uint8))[0]
    img, mask, gt = img[box], mask[box], gt[box]
    for e in EROSIONS:
        m = ndi.binary_erosion(mask, structure=np.ones((3, 3, 1)), iterations=e) if e else mask
        for t in THRESHOLDS:
            lab, n = ndi.label(m & (img >= t) & (img <= 100))
            size = np.bincount(lab.ravel(), minlength=n + 1)[1:]
            hit = np.bincount(lab[gt], minlength=n + 1)[1:]
            for v in MIN_ML:
                keep = size * vox >= v
                res[(e, t, v)].append((hit[keep].sum(), size[keep].sum(), total))
    print(f"{i}/{len(train)}", end="\r", flush=True)

table = []
for (e, t, v), rows in res.items():
    tp, pred, total = np.array(rows, dtype=float).T
    dice = 2 * tp / np.maximum(pred + total, 1)
    sens = tp / np.maximum(total, 1)
    prec = tp / np.maximum(pred, 1)
    table.append([e, t, v, round(dice.mean(), 4), round(np.median(dice), 4),
                  round(sens.mean(), 4), round(prec.mean(), 4)])

table.sort(key=lambda r: -r[3])
head = ["erosion_px", "threshold", "min_ml", "mean_dice", "median_dice", "sensitivity", "precision"]
with open("post_results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(head)
    w.writerows(table)

print(head)
for r in table[:8]:
    print(r)
print("baseline:", next(r for r in table if r[:3] == [0, 49, 0]))