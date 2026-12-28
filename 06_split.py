from pathlib import Path
import csv
import random
import nibabel as nib
import numpy as np

root = Path("bhsd/label_192")
out = Path("splits.csv")
if out.exists():
    raise SystemExit("splits.csv already exists. Do not re-split.")

# 1) group files by patient (assumed: the first ID in the file name)
patients = {}
for path in sorted((root / "ground truths").glob("*.nii.gz")):
    mask = nib.load(path)
    voxel_ml = np.prod(mask.header.get_zooms()[:3]) / 1000
    volume = float((np.asanyarray(mask.dataobj) > 0).sum() * voxel_ml)
    patients.setdefault(path.name[:11], []).append((path.name, volume))

# 2) sort by bleed volume, so every split gets small and large bleeds
order = sorted(patients, key=lambda p: (sum(v for _, v in patients[p]), p))
rng = random.Random(42)                    # fixed seed = same split every time
split = {}
for i in range(0, len(order), 5):
    names = ["train", "train", "train", "val", "test"]
    rng.shuffle(names)
    split.update(zip(order[i:i + 5], names))

# 3) save and summarize
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["file", "patient", "split", "bleed_ml"])
    for p in sorted(patients):
        for name, volume in patients[p]:
            w.writerow([name, p, split[p], round(volume, 2)])

for s in ["train", "val", "test"]:
    vols = [v for p in patients if split[p] == s for _, v in patients[p]]
    n = sum(split[p] == s for p in patients)
    print(f"{s:5} | patients {n} | scans {len(vols)} | median bleed {np.median(vols):.1f} ml")