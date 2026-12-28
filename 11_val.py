import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from prep import load_mask
from skull import masks

with open("splits.csv") as f:
    val = [r for r in csv.DictReader(f) if r["split"] == "val"]
with open("craniectomy.csv") as f:
    cran = {r["scan"]: r["craniectomy"] for r in csv.DictReader(f)}

rows, review = [], []
for i, r in enumerate(val, 1):
    name = r["file"]
    scan = name.split(".nii")[0]
    hu, v2, v3, _ = masks(name)
    gt = load_mask(name)
    total = int(gt.sum())
    k2, k3 = int((gt & v2).sum()), int((gt & v3).sum())
    p2, p3 = (100 * k2 / total, 100 * k3 / total) if total else (np.nan, np.nan)
    rows.append(dict(scan=scan, patient=r["patient"], craniectomy=cran[scan],
                     bleed_voxels=total, kept_v2=k2, kept_v3=k3, pct_v2=p2, pct_v3=p3))
    if total and p3 < 99:
        z = int((gt & ~v3).sum(axis=(0, 1)).argmax())
        review.append((p3, scan, z, hu[:, :, z].copy(), gt[:, :, z], v3[:, :, z]))
    print(f"{i}/{len(val)} done")

with open("val_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

good = [r for r in rows if r["bleed_voxels"]]
total = sum(r["bleed_voxels"] for r in good)
for v in ("v2", "v3"):
    pct = np.array([r[f"pct_{v}"] for r in good])
    print(f"{v}: overall {100 * sum(r[f'kept_{v}'] for r in good) / total:.2f}% | "
          f"mean {pct.mean():.2f}% | median {np.median(pct):.2f}% | min {pct.min():.2f}% | "
          f"scans < 95%: {(pct < 95).sum()} of {len(pct)}")

pat = {}
for r in good:
    p = pat.setdefault(r["patient"], [0, 0, 0])
    p[0] += r["kept_v2"]
    p[1] += r["kept_v3"]
    p[2] += r["bleed_voxels"]
diff = np.array([(b - a) / t for a, b, t in pat.values()])
print(f"patients: {len(diff)} | v3 better: {(diff > 0).sum()} | worse: {(diff < 0).sum()}")
if diff.any():
    print(f"Wilcoxon p = {wilcoxon(diff).pvalue:.4g}")

print("\nCraniectomy (1) and uncertain (?) scans:")
for r in good:
    if r["craniectomy"] != "0":
        print(f"  {r['scan'][:11]} [{r['craniectomy']}] v2 {r['pct_v2']:.1f}% -> v3 {r['pct_v3']:.1f}%")

review = sorted(review, key=lambda x: x[0])[:6]
if review:
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (p, scan, z, img, gt, m) in zip(axes.ravel(), review):
        ax.imshow(np.rot90(img), cmap="gray", vmin=0, vmax=80)
        ax.contour(np.rot90(m), levels=[0.5], colors="lime", linewidths=0.7)
        ax.contour(np.rot90(gt), levels=[0.5], colors="red", linewidths=0.7)
        ax.set_title(f"{scan[:11]} z={z} | {p:.1f}%")
    plt.tight_layout()
    plt.savefig("11_val_worst.png", dpi=150)
    print("Saved: 11_val_worst.png")