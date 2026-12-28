from pathlib import Path
import csv
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

root = Path("bhsd/label_192")
train = [r["file"] for r in csv.DictReader(open("splits.csv")) if r["split"] == "train"]


def load_hu(name):
    hu = nib.load(root / "images" / name).get_fdata(dtype=np.float32)
    if name.startswith("ID_a429fd9a"):
        hu[hu >= 4095] = -1024                       # padding stored as 4095
    return np.clip(hu, -1024, 3071)


def brain_mask(hu):
    soft = (hu > 0) & (hu < 100)                     # brain + blood range
    disk = ndi.generate_binary_structure(2, 1)[:, :, None]
    opened = ndi.binary_opening(soft, structure=disk, iterations=2)
    lab, n = ndi.label(opened)
    if n == 0:
        return opened
    brain = lab == np.bincount(lab.ravel())[1:].argmax() + 1   # largest 3D part
    brain = ndi.binary_dilation(brain, structure=disk, iterations=2) & soft
    for k in range(brain.shape[2]):
        brain[:, :, k] = ndi.binary_fill_holes(brain[:, :, k])
    return brain


results, worst = [], []
for i, name in enumerate(train, 1):
    hu = load_hu(name)
    gt = np.asanyarray(nib.load(root / "ground truths" / name).dataobj) > 0
    brain = brain_mask(hu)
    kept = (gt & brain).sum() / gt.sum()
    results.append((float(kept), int((gt & brain).sum()), int(gt.sum())))
    k = int((gt & ~brain).sum(axis=(0, 1)).argmax())  # slice losing the most
    worst.append((float(kept), name, hu[:, :, k].copy(), gt[:, :, k], brain[:, :, k]))
    worst = sorted(worst, key=lambda w: w[0])[:6]
    if i % 20 == 0:
        print("done", i, "of", len(train))

kept = np.array([r[0] for r in results])
print(f"Bleed kept, all voxels: {100 * sum(r[1] for r in results) / sum(r[2] for r in results):.1f}%")
print(f"Per scan: mean {100 * kept.mean():.1f}% | median {100 * np.median(kept):.1f}%")
print("Scans keeping less than 90%:", int((kept < 0.9).sum()), "of", len(kept))

fig, axes = plt.subplots(2, 3, figsize=(13, 9))
for ax in axes.ravel():
    ax.axis("off")
for ax, (v, name, img, gt, brain) in zip(axes.ravel(), worst):
    ax.imshow(np.rot90(img), cmap="gray", vmin=0, vmax=80)
    ax.contour(np.rot90(brain), levels=[0.5], colors="lime", linewidths=0.7)
    ax.contour(np.rot90(gt), levels=[0.5], colors="red", linewidths=0.7)
    ax.set_title(f"{name[:11]} | kept {100 * v:.0f}%")
plt.tight_layout()
plt.savefig("07_worst.png", dpi=150)
print("Saved: 07_worst.png")