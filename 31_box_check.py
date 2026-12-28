import csv
from scipy import ndimage as ndi
from prep import load_mask
from skull import masks

with open("splits.csv") as f:
    rows = [r for r in csv.DictReader(f) if r["split"] in ("train", "val")]

found = []
for i, r in enumerate(rows, 1):
    _, _, mask, _ = masks(r["file"])
    gt = load_mask(r["file"]).astype(bool)
    box = ndi.find_objects(mask.astype("uint8"))[0]
    outside = int(gt.sum() - gt[box].sum())  # bleed voxels outside the box
    if outside:
        found.append((r["split"], r["file"], outside, int(gt.sum())))
    print(f"\r{i}/{len(rows)}", end="", flush=True)

print(f"\nScans with bleed outside the box: {len(found)}")
for split, name, out, total in found:
    print(f"{split:5s} {name}  outside={out}  ({100 * out / total:.3f}% of bleed)")
