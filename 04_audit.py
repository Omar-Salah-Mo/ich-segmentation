from pathlib import Path
import nibabel as nib
import numpy as np

root = Path("bhsd/label_192")
odd, affine = [], []

for path in sorted((root / "images").glob("*.nii.gz")):
    ct_nii = nib.load(path)
    gt_nii = nib.load(root / "ground truths" / path.name)
    ct = ct_nii.get_fdata(dtype=np.float32)
    gt = np.asanyarray(gt_nii.dataobj)

    # 1) biggest difference between image and mask geometry
    if not np.allclose(ct_nii.affine, gt_nii.affine):
        diff = np.abs(ct_nii.affine - gt_nii.affine).max()
        affine.append((path.name, float(diff)))

    # 2) values outside the usual CT range
    out = (ct < -2048) | (ct > 3071)
    if out.any():
        odd.append((path.name, float(ct.min()), float(ct.max()),
                    int(out.sum()), int((out & (gt > 0)).sum())))

print("Affine mismatches:", len(affine))
for name, d in affine:
    print(f"  {name} | max difference: {d:.6f}")

print("Files with unusual values:", len(odd))
for name, lo, hi, n, in_bleed in sorted(odd, key=lambda r: -r[3]):
    print(f"  {name} | min {lo:.0f} | max {hi:.0f} | voxels {n} | inside bleed {in_bleed}")