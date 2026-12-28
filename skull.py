import csv

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from prep import ROOT, load_hu, load_mask, brain_mask, largest

MARGIN_MM = 6      # assumed scalp thickness
MIN_GAP_DEG = 15   # ignore smaller openings in the bone


def open_skull(hu, base, spacing):
    out = base.copy()
    yy, xx = np.indices(hu.shape[:2])
    for k in range(hu.shape[2]):
        b = base[:, :, k]
        if not b.any():
            continue
        s = hu[:, :, k]
        head = largest(ndi.binary_opening(s > -200, iterations=2))
        bone = (s > 200) & head
        cy, cx = ndi.center_of_mass(b)
        ang = np.floor(np.degrees(np.arctan2(yy - cy, xx - cx))).astype(int) % 360
        has_bone = np.zeros(360, dtype=bool)
        has_bone[ang[bone]] = True
        gap = ndi.binary_opening(np.tile(~has_bone, 3), structure=np.ones(MIN_GAP_DEG))[360:720]
        if not gap.any():
            continue
        depth = ndi.distance_transform_edt(ndi.binary_fill_holes(head), sampling=spacing)
        cand = gap[ang] & (depth > MARGIN_MM) & (s > -10) & (s < 100)
        cand = ndi.binary_opening(cand, iterations=2)
        lab, _ = ndi.label(cand)
        touch = np.unique(lab[ndi.binary_dilation(b, iterations=3) & cand])
        add = np.isin(lab, touch[touch > 0])
        out[:, :, k] = ndi.binary_fill_holes(b | add) & ~bone
    return out


def masks(name):
    """Return hu, v2 mask, v3 mask and voxel size in mm for one scan."""
    hu = load_hu(name)
    zooms = nib.load(f"{ROOT}/images/{name}").header.get_zooms()[:3]
    v2 = brain_mask(hu)
    return hu, v2, open_skull(hu, v2, zooms[:2]), zooms


if __name__ == "__main__":   # reproduction check, train only
    with open("splits.csv") as f:
        train = [r["file"] for r in csv.DictReader(f) if r["split"] == "train"]
    rows = []
    for i, name in enumerate(train, 1):
        _, v2, v3, zooms = masks(name)
        gt = load_mask(name)
        vox = np.prod(zooms) / 1000
        rows.append(((gt & v2).sum(), (gt & v3).sum(), gt.sum(), v2.sum() * vox, v3.sum() * vox))
        if i % 20 == 0:
            print("done", i, "of", len(train))

    r = np.array(rows, dtype=float)
    for label, kept, ml in (("v2", r[:, 0], r[:, 3]), ("v3", r[:, 1], r[:, 4])):
        per = kept / r[:, 2]
        print(f"{label}: all voxels {100 * kept.sum() / r[:, 2].sum():.1f}% | mean {100 * per.mean():.1f}% "
              f"| below 90%: {(per < 0.9).sum()} | median volume {np.median(ml):.0f} ml")
    added = r[:, 4] - r[:, 3]
    print(f"Added volume: median {np.median(added):.1f} ml | max {added.max():.0f} ml")