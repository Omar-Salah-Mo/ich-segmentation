import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from prep import load_hu

name = next(r["file"] for r in csv.DictReader(open("splits.csv"))
            if r["file"].startswith("ID_0c3eef60") and r["split"] == "train")
hu = load_hu(name).astype(np.float64)
slices = [0, int(hu.shape[2] * 0.6)]                 # face slice, brain slice

fig, axes = plt.subplots(2, 2, figsize=(10, 10))
for col, k in enumerate(slices):
    s = hu[:, :, k]
    mean = ndi.uniform_filter(s, 5)
    std = np.sqrt(np.maximum(ndi.uniform_filter(s * s, 5) - mean ** 2, 0))
    axes[0, col].imshow(np.rot90(s), cmap="gray", vmin=0, vmax=80)
    axes[0, col].set_title(f"slice {k}")
    axes[1, col].imshow(np.rot90(std), cmap="magma", vmin=0, vmax=15)
    axes[1, col].set_title("local std (texture)")
for ax in axes.ravel():
    ax.axis("off")
plt.tight_layout()
plt.savefig("32_texture.png", dpi=140)
print("Saved: 32_texture.png")
