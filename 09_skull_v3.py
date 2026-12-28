import csv
import matplotlib.pyplot as plt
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


def figure(items, path):
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, title, img, gt, b2, b3) in zip(axes.ravel(), items):
        ax.imshow(np.rot90(img), cmap="gray", vmin=0, vmax=80)
        for m, color in ((b3, "lime"), (b2, "yellow"), (gt, "red")):
            ax.contour(np.rot90(m), levels=[0.5], colors=color, linewidths=0.7)
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print("Saved:", path)


train = [r["file"] for r in csv.DictReader(open("splits.csv")) if r["split"] == "train"]
rows, worst, added = [], [], []
for i, name in enumerate(train, 1):
    hu, gt = load_hu(name), load_mask(name)
    zooms = nib.load(f"{ROOT}/images/{name}").header.get_zooms()[:3]
    v2 = brain_mask(hu)
    v3 = open_skull(hu, v2, zooms[:2])
    vox = np.prod(zooms) / 1000
    k2, k3 = (gt & v2).sum(), (gt & v3).sum()
    total = gt.sum()
    extra_ml = (v3.sum() - v2.sum()) * vox
    rows.append((k2, k3, total, v2.sum() * vox, v3.sum() * vox, extra_ml))

    k = int((gt & ~v2).sum(axis=(0, 1)).argmax())
    title = f"{name[:11]} | {100 * k2 / total:.0f}% -> {100 * k3 / total:.0f}%"
    worst.append((k2 / total, title, hu[:, :, k].copy(), gt[:, :, k], v2[:, :, k], v3[:, :, k]))
    worst = sorted(worst, key=lambda w: w[0])[:6]

    k = int((v3 & ~v2).sum(axis=(0, 1)).argmax())
    title = f"{name[:11]} | +{extra_ml:.0f} ml"
    added.append((-extra_ml, title, hu[:, :, k].copy(), gt[:, :, k], v2[:, :, k], v3[:, :, k]))
    added = sorted(added, key=lambda w: w[0])[:6]
    if i % 20 == 0:
        print("done", i, "of", len(train))

r = np.array(rows, dtype=float)
for label, kept, ml in (("v2", r[:, 0], r[:, 3]), ("v3", r[:, 1], r[:, 4])):
    per = kept / r[:, 2]
    print(f"{label}: all voxels {100 * kept.sum() / r[:, 2].sum():.1f}% | mean {100 * per.mean():.1f}% "
          f"| below 90%: {(per < 0.9).sum()} | median volume {np.median(ml):.0f} ml")
print(f"Added volume: median {np.median(r[:, 5]):.1f} ml | max {r[:, 5].max():.0f} ml")

figure(worst, "09_worst.png")
figure(added, "09_added.png")