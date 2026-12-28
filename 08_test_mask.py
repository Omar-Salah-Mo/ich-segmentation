import csv
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from prep import ROOT, load_hu, load_mask, brain_mask

train = [r["file"] for r in csv.DictReader(open("splits.csv")) if r["split"] == "train"]
results, worst = [], []
for i, name in enumerate(train, 1):
    hu, gt = load_hu(name), load_mask(name)
    brain = brain_mask(hu)
    zooms = nib.load(f"{ROOT}/images/{name}").header.get_zooms()[:3]
    ml = brain.sum() * np.prod(zooms) / 1000
    kept = (gt & brain).sum() / gt.sum()
    results.append((float(kept), int((gt & brain).sum()), int(gt.sum()), float(ml)))
    k = int((gt & ~brain).sum(axis=(0, 1)).argmax())
    worst.append((float(kept), name, hu[:, :, k].copy(), gt[:, :, k], brain[:, :, k]))
    worst = sorted(worst, key=lambda w: w[0])[:6]
    if i % 20 == 0:
        print("done", i, "of", len(train))

r = np.array(results)
print(f"Bleed kept, all voxels: {100 * r[:, 1].sum() / r[:, 2].sum():.1f}%")
print(f"Per scan: mean {100 * r[:, 0].mean():.1f}% | median {100 * np.median(r[:, 0]):.1f}%")
print("Scans keeping less than 90%:", int((r[:, 0] < 0.9).sum()), "of", len(r))
print(f"Median mask volume: {np.median(r[:, 3]):.0f} ml")

fig, axes = plt.subplots(2, 3, figsize=(13, 9))
for ax in axes.ravel():
    ax.axis("off")
for ax, (v, name, img, gt, brain) in zip(axes.ravel(), worst):
    ax.imshow(np.rot90(img), cmap="gray", vmin=0, vmax=80)
    ax.contour(np.rot90(brain), levels=[0.5], colors="lime", linewidths=0.7)
    ax.contour(np.rot90(gt), levels=[0.5], colors="red", linewidths=0.7)
    ax.set_title(f"{name[:11]} | kept {100 * v:.0f}%")
plt.tight_layout()
plt.savefig("08_worst.png", dpi=150)
print("Saved: 08_worst.png")