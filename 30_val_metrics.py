import csv
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import wilcoxon

OUT = "val_metrics.csv"
if Path(OUT).exists():
    raise SystemExit(OUT + " already exists")

# load the functions of 17_rf.py without running the experiment again
exec(Path("17_rf.py").read_text().split('with open("splits.csv") as f:')[0])
assert not QUICK

with open("splits.csv") as f:
    rows = list(csv.DictReader(f))
train = [r["file"] for r in rows if r["split"] == "train"]
val = [r["file"] for r in rows if r["split"] == "val"]

# same settings as 19_rf_val.py
with open("rf_scan_results.csv") as f:
    cv = {r["fold"]: r for r in csv.DictReader(f) if r["method"] == "all"}
t_rf = float(np.median([float(r["t"]) for r in cv.values()]))
v_rf = float(np.median([float(r["min_ml"]) for r in cv.values()]))
with open("val_rf_results.csv") as f:
    saved = {r["file"]: r for r in csv.DictReader(f)}

files = {n: prepare(n) for n in train + val}
base_i = int(np.mean([np.load(files[n])["base"] for n in train], axis=0).argmax())
e, t_base, v_base = BASE_GRID[base_i]
top = np.sort(np.mean([np.load(files[n])["base"] for n in train], axis=0))[::-1]
print(f"Baseline margin, best vs second (train): {top[0] - top[1]:.6f}")
print(f"Baseline: erosion={e} threshold={t_base} min_ml={v_base} | RF: t={t_rf} min_ml={v_rf}")
rf = train_rf(train, SETS["all"])


def drop_small(binary, vox, min_ml):
    lab, _ = ndi.label(binary)
    keep = np.bincount(lab.ravel()) * vox >= min_ml
    keep[0] = False  # background
    return keep[lab]


def hd95(pred, gt, spacing):
    if not pred.any() or not gt.any():
        return np.nan  # undefined, as written in the log
    box = ndi.find_objects((pred | gt).astype(np.uint8))[0]
    a, b = pred[box], gt[box]
    sa = a ^ ndi.binary_erosion(a)  # surface voxels
    sb = b ^ ndi.binary_erosion(b)
    d_ab = ndi.distance_transform_edt(~sb, sampling=spacing)[sa]
    d_ba = ndi.distance_transform_edt(~sa, sampling=spacing)[sb]
    return float(np.percentile(np.concatenate([d_ab, d_ba]), 95))


def scores(pred, gt):
    tp = (pred & gt).sum()
    return (2 * tp / max(pred.sum() + gt.sum(), 1),
            tp / max(gt.sum(), 1),
            tp / max(pred.sum(), 1))


res = []
for i, n in enumerate(val, 1):
    hu, _, mask, zooms = masks(n)
    gt = load_mask(n).astype(bool)
    box = ndi.find_objects(mask.astype(np.uint8))[0]
    d = np.load(files[n])
    vox = float(d["vox"])

    # baseline prediction
    img = ndi.gaussian_filter(hu, sigma=(1, 1, 0))[box]
    m = mask[box]
    if e:
        m = ndi.binary_erosion(m, structure=np.ones((3, 3, 1)), iterations=e)
    base = np.zeros(gt.shape, dtype=bool)
    base[box] = drop_small(m & (img >= t_base) & (img <= 100), vox, v_base)

    # random forest prediction
    p = rf.predict_proba(d["X"][:, SETS["all"]].astype(np.float32))[:, 1]
    vol = np.zeros(tuple(d["shape"]), dtype=bool)
    vol.ravel()[d["idx"][p >= t_rf]] = True
    pred = np.zeros(gt.shape, dtype=bool)
    pred[box] = drop_small(vol, vox, v_rf)

    row = {"file": n}
    for name, x, col in (("base", base, "base_dice"), ("rf", pred, "dice")):
        dice, sens, prec = scores(x, gt)
        check = scores(x[box], gt[box])[0] if name == "base" else dice
        assert abs(check - float(saved[n][col])) < 1e-6, f"{n} {name}: {dice} != {saved[n][col]}"
        row.update({f"{name}_dice": dice, f"{name}_sens": sens, f"{name}_prec": prec,
                    f"{name}_hd95": hd95(x, gt, zooms[:3]), f"{name}_empty": int(not x.any())})
    res.append(row)
    print(f"{i}/{len(val)} ok", flush=True)

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(res[0]))
    w.writeheader()
    w.writerows(res)

col = lambda k: np.array([r[k] for r in res], dtype=float)
print("\nAll Dice values match val_rf_results.csv")
for name in ("base", "rf"):
    for k in ("sens", "prec", "hd95"):
        x = col(f"{name}_{k}")
        x = x[~np.isnan(x)]
        print(f"{name:4s} {k:4s} n={len(x)} mean={x.mean():.3f} std={x.std(ddof=1):.3f} median={np.median(x):.3f}")
    print(f"{name:4s} empty predictions: {int(col(name + '_empty').sum())}")

both = ~np.isnan(col("base_hd95")) & ~np.isnan(col("rf_hd95"))
diff = col("rf_hd95")[both] - col("base_hd95")[both]
print(f"HD95 RF - baseline (n={both.sum()}): median {np.median(diff):+.2f} mm | Wilcoxon p = {wilcoxon(diff).pvalue:.3g}")
