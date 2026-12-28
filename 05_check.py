from pathlib import Path
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

root = Path("bhsd/label_192")
# first: the 0..4095 file, then the 4 affine mismatches
ids = ["ID_a429fd9a", "ID_089596a9", "ID_727c946e", "ID_88dbe13f", "ID_cb4c887c"]

fig, axes = plt.subplots(2, 3, figsize=(13, 9))
for ax, pid in zip(axes.ravel(), ids):
    path = next((root / "images").glob(pid + "*.nii.gz"))
    ct_nii = nib.load(path)
    gt_nii = nib.load(root / "ground truths" / path.name)
    ct = ct_nii.get_fdata(dtype=np.float32)
    gt = np.asanyarray(gt_nii.dataobj) > 0

    diff = np.abs(ct_nii.affine - gt_nii.affine)
    k = int(gt.sum(axis=(0, 1)).argmax())      # slice with the biggest bleed
    inside = float(np.median(ct[gt]))
    print(pid, "| median inside bleed:", inside,
          f"| rotation/spacing diff: {diff[:3, :3].max():.4f}",
          f"| shift diff (mm): {diff[:3, 3].max():.4f}")

    level = 1064 if inside > 500 else 40       # shifted values need a shifted window
    ax.imshow(np.rot90(ct[:, :, k]), cmap="gray", vmin=level - 40, vmax=level + 40)
    ax.contour(np.rot90(gt[:, :, k]), levels=[0.5], colors="red", linewidths=0.8)
    ax.set_title(f"{pid} | slice {k + 1}")

for ax in axes.ravel():
    ax.axis("off")
plt.tight_layout()
plt.savefig("05_check.png", dpi=150)
print("Saved: 05_check.png")