import csv
import numpy as np
from scipy import ndimage as ndi
from prep import load_mask
from skull import masks

train = [r["file"] for r in csv.DictReader(open("splits.csv")) if r["split"] == "train"]
GS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
kept = {(g, m): [] for g in GS for m in ("alone", "+D150")}
drop = {k: 0 for k in kept}
total, clean = [], 0
for i, name in enumerate(train, 1):
    hu, _, mask, zooms = masks(name)
    bleed = (load_mask(name) & mask).sum(axis=(0, 1))
    used = mask.any(axis=(0, 1))
    frac = np.zeros(mask.shape[2])
    for k in np.flatnonzero(used):
        s = hu[:, :, k].astype(np.float64)
        mean = ndi.uniform_filter(s, 5)
        std = np.sqrt(np.maximum(ndi.uniform_filter(s * s, 5) - mean ** 2, 0))
        inner = ndi.binary_erosion(mask[:, :, k], structure=np.ones((3, 3)), iterations=3)
        if inner.any():
            frac[k] = (std[inner] > 8).mean()
    low = (np.flatnonzero(used).max() - np.arange(mask.shape[2])) * float(zooms[2]) > 150
    total.append(bleed.sum())
    clean += (used & (bleed == 0)).sum()
    for g in GS:
        for m, out in (("alone", frac > g), ("+D150", (frac > g) | low)):
            kept[(g, m)].append(bleed[~out].sum())
            drop[(g, m)] += (used & (bleed == 0) & out).sum()
    if i % 20 == 0:
        print("done", i, flush=True)

total = np.array(total)
for g in GS:
    for m in ("alone", "+D150"):
        k = np.array(kept[(g, m)])
        per = k[total > 0] / total[total > 0]
        print(f"G={g} {m}: bleed kept {100 * k.sum() / total.sum():.2f}% | worst scan {100 * per.min():.1f}% "
              f"| clean slices removed {drop[(g, m)]} of {clean}")
