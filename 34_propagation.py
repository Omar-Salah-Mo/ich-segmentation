import csv
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from skull import masks

ROOT = Path("bhsd/label_192")

def find(folder, name):
    return next((ROOT / folder).glob(name.split(".")[0] + "*"))

def propagate(mask, F):
    out = np.zeros_like(mask)
    start = int(mask.sum(axis=(0, 1)).argmax())
    out[:, :, start] = mask[:, :, start]
    for order in (range(start + 1, mask.shape[2]), range(start - 1, -1, -1)):
        prev = mask[:, :, start]
        for z in order:
            lab, k = ndi.label(mask[:, :, z])
            near = ndi.binary_dilation(prev, iterations=3)
            for i in range(1, k + 1):
                comp = lab == i
                if near[comp].mean() >= F:
                    out[:, :, z] |= comp
            if out[:, :, z].any():
                prev = out[:, :, z]
    return out

def top_distance(mask, name, zmm, D=150):
    up = nib.aff2axcodes(nib.load(find("images", name)).affine)[2] == "S"
    z = np.arange(mask.shape[2])
    has = np.flatnonzero(mask.any(axis=(0, 1)))
    top = has.max() if up else has.min()
    return mask & (np.abs(top - z) * zmm <= D)[None, None, :]

methods = ["D150", "prop0.3", "prop0.5", "prop0.7"]
stats = {m: dict(kept=0, total=0, worst=1.0, vox=0, allvox=0, sl=0, allsl=0) for m in methods}

with open("splits.csv") as f:
    names = [r["file"] for r in csv.DictReader(f) if r["split"] == "train"]

for n, name in enumerate(names, 1):
    hu, v2, v3, zooms = masks(name)
    v3 = v3.astype(bool)
    gt = nib.load(find("ground truths", name)).get_fdata() > 0
    bleed = gt & v3
    clean = ~gt.any(axis=(0, 1)) & v3.any(axis=(0, 1))
    for m in methods:
        new = top_distance(v3, name, zooms[2]) if m == "D150" else propagate(v3, float(m[4:]))
        s = stats[m]
        k, t = int((bleed & new).sum()), int(bleed.sum())
        s["kept"] += k
        s["total"] += t
        if t:
            s["worst"] = min(s["worst"], k / t)
        s["vox"] += int((v3 & ~new)[:, :, clean].sum())
        s["allvox"] += int(v3[:, :, clean].sum())
        s["sl"] += int((~new.any(axis=(0, 1)) & clean).sum())
        s["allsl"] += int(clean.sum())
    print(n, "/", len(names), flush=True)

for m, s in stats.items():
    print(f"{m}: bleed kept {100*s['kept']/s['total']:.2f}% | worst {100*s['worst']:.1f}% | "
          f"clean voxels removed {100*s['vox']/s['allvox']:.2f}% | clean slices removed {s['sl']}/{s['allsl']}")
