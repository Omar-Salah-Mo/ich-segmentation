import csv

import nibabel as nib
import numpy as np

from prep import ROOT, load_hu

with open("splits.csv") as f:
    train = [r["file"] for r in csv.DictReader(f) if r["split"] == "train"]

hist = np.zeros((6, 4096), dtype=np.int64)   # label x (HU + 1024)
scans = np.zeros(6, dtype=int)
for i, name in enumerate(train, 1):
    hu = load_hu(name)
    lab = np.rint(np.asanyarray(nib.load(f"{ROOT}/ground truths/{name}").dataobj)).astype(int)
    for c in range(1, 6):
        v = hu[lab == c]
        if v.size:
            scans[c] += 1
            hist[c] += np.bincount(np.rint(v).astype(int) + 1024, minlength=4096)
    print(f"{i}/{len(train)}", end="\r", flush=True)

total = hist.sum()
print("\nlabel | scans | % of bleed | HU p10 / median / p90 | % below 49 HU")
for c in range(1, 6):
    n = hist[c].sum()
    if n == 0:
        print(f"{c:5d} | none")
        continue
    cum = hist[c].cumsum() / n
    p10, p50, p90 = (int(np.searchsorted(cum, q)) - 1024 for q in (0.1, 0.5, 0.9))
    print(f"{c:5d} | {scans[c]:5d} | {100 * n / total:9.1f}% | {p10:4d} / {p50:4d} / {p90:4d} | "
          f"{100 * cum[49 + 1023]:5.1f}%")