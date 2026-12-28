import csv
import numpy as np
from prep import load_mask
from skull import masks

train = [r["file"] for r in csv.DictReader(open("splits.csv")) if r["split"] == "train"]
DS = range(100, 181, 10)
kept, drop, total, clean = {d: [] for d in DS}, {d: 0 for d in DS}, [], 0
for i, name in enumerate(train, 1):
    _, _, mask, zooms = masks(name)
    g = (load_mask(name) & mask).sum(axis=(0, 1))
    used = mask.any(axis=(0, 1))
    top = np.flatnonzero(used).max()
    depth = (top - np.arange(mask.shape[2])) * float(zooms[2])
    total.append(g.sum())
    clean += (used & (g == 0)).sum()
    for d in DS:
        kept[d].append(g[depth <= d].sum())
        drop[d] += (used & (g == 0) & (depth > d)).sum()
    if i % 20 == 0:
        print("done", i, flush=True)

total = np.array(total)
for d in DS:
    k = np.array(kept[d])
    per = k[total > 0] / total[total > 0]
    print(f"D={d}: bleed kept {100 * k.sum() / total.sum():.2f}% | worst scan {100 * per.min():.1f}% "
          f"| clean slices removed {drop[d]} of {clean}")
