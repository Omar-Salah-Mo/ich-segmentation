import csv
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import convex_hull_image
from prep import load_mask, largest
from skull import masks

train = [r["file"] for r in csv.DictReader(open("splits.csv")) if r["split"] == "train"]
FS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
kept, total, clean, drop = {f: [] for f in FS}, [], 0, {f: 0 for f in FS}
for i, name in enumerate(train, 1):
    hu, _, mask, _ = masks(name)
    gt = load_mask(name) & mask
    fill = np.zeros(mask.shape[2])
    for k in range(mask.shape[2]):
        s = hu[:, :, k]
        bone = (s > 200) & largest(ndi.binary_opening(s > -200, iterations=2))
        if mask[:, :, k].any() and bone.sum() >= 200:
            fill[k] = mask[:, :, k].sum() / convex_hull_image(bone).sum()
    used, g = mask.any(axis=(0, 1)), gt.sum(axis=(0, 1))
    total.append(g.sum())
    clean += (used & (g == 0)).sum()
    for f in FS:
        kept[f].append(g[np.maximum.accumulate(fill >= f)].sum())
        drop[f] += (used & (g == 0) & ~np.maximum.accumulate(fill >= f)).sum()
    if i % 20 == 0:
        print("done", i, flush=True)

total = np.array(total)
for f in FS:
    k = np.array(kept[f])
    per = k[total > 0] / total[total > 0]
    print(f"F={f}: bleed kept {100 * k.sum() / total.sum():.2f}% | worst scan {100 * per.min():.1f}% "
          f"| clean slices removed {drop[f]} of {clean}")
