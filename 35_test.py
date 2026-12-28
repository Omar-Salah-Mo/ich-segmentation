import csv, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import wilcoxon

PART = sys.argv[1]
assert PART in ("val", "test")
OUT = Path(f"final_{PART}_metrics.csv")
if PART == "test" and OUT.exists():
    raise SystemExit("Test already run")

# load the functions of 17_rf.py without running the experiment
exec(Path("17_rf.py").read_text().split('with open("splits.csv") as f:')[0])
assert not QUICK

with open("splits.csv") as f:
    rows = list(csv.DictReader(f))
train = [r["file"] for r in rows if r["split"] == "train"]
names = [r["file"] for r in rows if r["split"] == PART]
patient = {r["file"]: r["patient"] for r in rows}
assert not {patient[n] for n in train} & {patient[n] for n in names}

with open("rf_scan_results.csv") as f:
    cv = {r["fold"]: r for r in csv.DictReader(f) if r["method"] == "all"}
assert len(cv) == 5
t_rf = float(np.median([float(r["t"]) for r in cv.values()]))
v_rf = float(np.median([float(r["min_ml"]) for r in cv.values()]))

files = {n: prepare(n) for n in train + names}
base_i = int(np.mean([np.load(files[n])["base"] for n in train], axis=0).argmax())
e, t_base, v_base = BASE_GRID[base_i]
print(f"Baseline: erosion={e} threshold={t_base} min_ml={v_base} | RF: t={t_rf} min_ml={v_rf}")
rf = train_rf(train, SETS["all"])


def drop_small(binary, vox, min_ml):
    lab, _ = ndi.label(binary)
    keep = np.bincount(lab.ravel()) * vox >= min_ml
    keep[0] = False
    return keep[lab]


def hd95(pred, gt, spacing):
    if not pred.any() or not gt.any():
        return np.nan
    box = ndi.find_objects((pred | gt).astype(np.uint8))[0]
    a, b = pred[box], gt[box]
    sa = a ^ ndi.binary_erosion(a)
    sb = b ^ ndi.binary_erosion(b)
    d_ab = ndi.distance_transform_edt(~sb, sampling=spacing)[sa]
    d_ba = ndi.distance_transform_edt(~sa, sampling=spacing)[sb]
    return float(np.percentile(np.concatenate([d_ab, d_ba]), 95))


def scores(pred, gt):
    tp = (pred & gt).sum()
    return dict(dice=2 * tp / max(pred.sum() + gt.sum(), 1),
                iou=tp / max((pred | gt).sum(), 1),
                sens=tp / max(gt.sum(), 1),
                prec=tp / max(pred.sum(), 1))


METHODS = ["base", "rf", "base_d150", "rf_d150"]
Path(f"preds_{PART}").mkdir(exist_ok=True)
res = []
for i, n in enumerate(names, 1):
    hu, _, mask, zooms = masks(n)
    gt = load_mask(n).astype(bool)
    labels = np.rint(np.asanyarray(nib.load(f"{ROOT}/ground truths/{n}").dataobj)).astype(np.uint8)
    box = ndi.find_objects(mask.astype(np.uint8))[0]
    d = np.load(files[n])
    vox = float(d["vox"])

    img = ndi.gaussian_filter(hu, sigma=(1, 1, 0))[box]
    m = mask[box]
    if e:
        m = ndi.binary_erosion(m, structure=np.ones((3, 3, 1)), iterations=e)
    preds = {k: np.zeros(gt.shape, dtype=bool) for k in ("base", "rf")}
    preds["base"][box] = drop_small(m & (img >= t_base) & (img <= 100), vox, v_base)

    p = rf.predict_proba(d["X"][:, SETS["all"]].astype(np.float32))[:, 1]
    vol = np.zeros(tuple(d["shape"]), dtype=bool)
    vol.ravel()[d["idx"][p >= t_rf]] = True
    preds["rf"][box] = drop_small(vol, vox, v_rf)

    # D=150: same definition as 28_top_distance.py
    top = np.flatnonzero(mask.any(axis=(0, 1))).max()
    keep = (top - np.arange(mask.shape[2])) * float(zooms[2]) <= 150
    for k in ("base", "rf"):
        preds[k + "_d150"] = preds[k] & keep[None, None, :]
    np.savez_compressed(f"preds_{PART}/{n.split('.nii')[0]}.npz", **preds)

    row = {"file": n, "patient": patient[n], "hypo": int(d["hypo"])}
    truth = gt.any(axis=(0, 1))
    for k in METHODS:
        x = preds[k]
        for key, value in scores(x, gt).items():
            row[f"{k}_{key}"] = float(value)
        row[f"{k}_hd95"] = hd95(x, gt, zooms[:3])
        row[f"{k}_empty"] = int(not x.any())
        said = x.any(axis=(0, 1))
        for key, val in (("TP", truth & said), ("FN", truth & ~said),
                         ("FP", ~truth & said), ("TN", ~truth & ~said)):
            row[f"{k}_{key}"] = int(val.sum())
        for c in range(1, 6):
            part = labels == c
            row[f"{k}_sens_l{c}"] = float((x & part).sum() / part.sum()) if part.any() else np.nan
    res.append(row)
    print(f"{i}/{len(names)}", flush=True)

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(res[0]))
    w.writeheader()
    w.writerows(res)

col = lambda k: np.array([r[k] for r in res], dtype=float)

if PART == "val":
    with open("val_rf_results.csv") as f:
        saved = {r["file"]: float(r["dice"]) for r in csv.DictReader(f)}
    assert all(abs(r["rf_dice"] - saved[r["file"]]) < 1e-6 for r in res)
    print("VAL CHECK OK: RF Dice matches val_rf_results.csv")

print(f"\n{PART}: {len(res)} scans")
for k in METHODS:
    print(f"\n== {k} ==")
    for key in ("dice", "iou", "sens", "prec", "hd95"):
        x = col(f"{k}_{key}")
        x = x[~np.isnan(x)]
        print(f"{key}: n={len(x)} mean={x.mean():.3f} std={x.std(ddof=1):.3f} median={np.median(x):.3f}")
    TP, FN, FP, TN = (int(col(f"{k}_{c}").sum()) for c in ("TP", "FN", "FP", "TN"))
    print(f"empty={int(col(k + '_empty').sum())} | slices TP={TP} FN={FN} FP={FP} TN={TN} "
          f"sens={TP / (TP + FN):.3f} spec={TN / (TN + FP):.3f}")
    for c, name in enumerate(["EDH", "IPH", "IVH", "SAH", "SDH"], 1):
        x = col(f"{k}_sens_l{c}")
        x = x[~np.isnan(x)]
        if len(x):
            print(f"{name}: sens={x.mean():.3f} (n={len(x)})")
    h = col(f"{k}_sens_l5")[col("hypo") == 1]
    if len(h):
        print(f"hypodense SDH: sens={np.nanmean(h):.3f} (n={len(h)})")

pats = sorted({r["patient"] for r in res})
for a, b in (("rf_d150", "base_d150"), ("rf", "base")):
    diff = [np.mean([r[a + "_dice"] - r[b + "_dice"] for r in res if r["patient"] == p]) for p in pats]
    print(f"\n{a} - {b} Dice per patient: {np.mean(diff):+.4f} | Wilcoxon p={wilcoxon(diff).pvalue:.3g}")
    both = ~np.isnan(col(a + "_hd95")) & ~np.isnan(col(b + "_hd95"))
    h = col(a + "_hd95")[both] - col(b + "_hd95")[both]
    print(f"{a} - {b} HD95 (n={both.sum()}): median {np.median(h):+.2f} mm | Wilcoxon p={wilcoxon(h).pvalue:.3g}")
