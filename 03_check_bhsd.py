from pathlib import Path
import nibabel as nib
import numpy as np

root = Path("bhsd/label_192")
images = sorted((root / "images").glob("*.nii.gz"))
total = bleed = empty = 0
sizes, labels, ids, bad = set(), set(), set(), []
lowest, highest = np.inf, -np.inf

for i, path in enumerate(images, 1):
    try:
        ct = nib.load(path).get_fdata(dtype=np.float32)
        gt = np.asanyarray(nib.load(root / "ground truths" / path.name).dataobj)
        assert ct.shape == gt.shape, "shape mismatch"
    except Exception as e:
        bad.append((path.name, str(e)))
        continue
    n = int((gt > 0).any(axis=(0, 1)).sum())
    total += ct.shape[2]
    bleed += n
    empty += (n == 0)
    sizes.add(ct.shape[:2])
    labels.update(int(v) for v in np.unique(gt))
    ids.add(path.name[:11])
    lowest, highest = min(lowest, ct.min()), max(highest, ct.max())
    if i % 20 == 0:
        print("checked", i, "of", len(images))

print("Images:", len(images), "| Broken:", len(bad), bad[:5])
print("Total slices:", total)
print("Slices with bleeding:", bleed)
print("Volumes with empty mask:", empty)
print("Unique first IDs:", len(ids))
print("Image sizes:", sizes)
print("Label values:", sorted(labels))
print("Value range:", lowest, "to", highest)
