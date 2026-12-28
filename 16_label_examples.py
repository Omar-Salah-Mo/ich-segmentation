import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from prep import ROOT, load_hu

def load_lab(name):
    return np.rint(np.asanyarray(nib.load(f"{ROOT}/ground truths/{name}").dataobj)).astype(int)

with open("splits.csv") as f:
    train = [r["file"] for r in csv.DictReader(f) if r["split"] == "train"]

best = {c: [] for c in range(1, 6)}
for name in train:
    lab = load_lab(name)
    for c in best:
        per_slice = (lab == c).sum(axis=(0, 1))
        if per_slice.max():
            best[c].append((int(per_slice.max()), name, int(per_slice.argmax())))

fig, axes = plt.subplots(5, 3, figsize=(10, 16))
for ax in axes.ravel():
    ax.axis("off")
for c, row in zip(best, axes):
    for ax, (_, name, z) in zip(row, sorted(best[c], reverse=True)[:3]):
        ax.imshow(np.rot90(load_hu(name)[:, :, z]), cmap="gray", vmin=0, vmax=80)
        ax.contour(np.rot90(load_lab(name)[:, :, z] == c), levels=[0.5], colors="red", linewidths=0.8)
        ax.set_title(f"label {c} | {name[:11]} z={z}", fontsize=9)
plt.tight_layout()
plt.savefig("16_labels.png", dpi=130)
print("Saved: 16_labels.png")