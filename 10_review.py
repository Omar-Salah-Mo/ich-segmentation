import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else HERE.parent
PER_PAGE = 6

with open(HERE / "splits.csv", newline="") as f:
    rows = list(csv.DictReader(f))
print("splits.csv columns:", list(rows[0]))

split_col = next((c for c in rows[0]
                  if {"train", "val"} <= {r[c].lower() for r in rows}), None)
if split_col is None:
    sys.exit("No column with train/val values in splits.csv")
keep = [r for r in rows if r[split_col].lower() in ("train", "val")]  # test excluded

files = [p for p in ROOT.rglob("*.nii*") if ".venv" not in p.parts]
print("NIfTI files found:", len(files))

def stem(text):
    return Path(text).name.split(".nii")[0]

def matches(value):
    key = stem(value)
    if len(key) < 4:
        return []
    return [p for p in files if key in stem(p.name)]

id_cols = [c for c in rows[0] if c != split_col]
id_col = max(id_cols, key=lambda c: sum(bool(matches(r[c])) for r in keep))

def is_ct(path):
    img = nib.load(path)
    mid = img.shape[2] // 2
    return np.asarray(img.dataobj[..., mid]).min() < -100  # masks are >= 0

scans, missing = {}, []
for r in keep:
    found = [p for p in matches(r[id_col]) if is_ct(p)]
    if not found:
        missing.append(r[id_col])
    for p in found:
        scans.setdefault(stem(p.name), (p, r[split_col]))

print(f"ID column: {id_col} | CT scans: {len(scans)} | missing rows: {len(missing)}")
if not scans:
    sys.exit("No CT files matched. Send me this output.")

out = HERE / "review"
out.mkdir(exist_ok=True)
items = sorted(scans.items())

for start in range(0, len(items), PER_PAGE):
    chunk = items[start:start + PER_PAGE]
    fig, axes = plt.subplots(len(chunk), 3, figsize=(9, 3 * len(chunk)), squeeze=False)
    for row, (name, (path, split)) in zip(axes, chunk):
        img = nib.load(path)
        depth = img.shape[2]
        for ax, frac in zip(row, (0.3, 0.5, 0.7)):
            z = int(frac * (depth - 1))
            sl = np.asarray(img.dataobj[..., z], dtype=float)
            sl[sl == 4095] = -1000  # padding
            ax.imshow(np.rot90(sl), cmap="gray", vmin=0, vmax=80)
            ax.set_title(f"{name} [{split}] z={z}", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / f"page_{start // PER_PAGE + 1:02d}.png", dpi=110)
    plt.close(fig)

table = HERE / "craniectomy.csv"
if table.exists():
    print("craniectomy.csv exists, not overwritten")
else:
    with open(table, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scan", "split", "craniectomy"])
        w.writerows([name, split, ""] for name, (_, split) in items)

print("Done. Pages in", out)