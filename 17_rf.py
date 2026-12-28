import csv, sys
from itertools import product
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier

from prep import ROOT, load_hu, load_mask, largest
from skull import masks

QUICK = "--quick" in sys.argv
TREES = 5 if QUICK else 50
SETS = {"hu": [0], "hu+local": [0, 1, 2, 3], "+dist": [0, 1, 2, 3, 4],
        "+sym": [0, 1, 2, 3, 5], "all": [0, 1, 2, 3, 4, 5]}
PROBS = np.arange(0.30, 0.96, 0.05)
MIN_ML = [0, 0.1, 0.5, 1.0]
BASE_GRID = list(product([0, 2, 4, 6], [45, 49, 53, 57], MIN_ML))   # same as 13_post.py
CACHE = Path("rf_cache")
CACHE.mkdir(exist_ok=True)


def mirror_coords(mask):
    proj = mask.sum(axis=2).astype(float)
    c = np.array(ndi.center_of_mass(proj))[:, None, None]
    p = np.indices(proj.shape) - c
    best = None
    for deg in range(-45, 46, 3):
        u = np.array([np.sin(np.radians(deg)), np.cos(np.radians(deg))])
        coords = c + np.einsum("ij,jkl->ikl", 2 * np.outer(u, u) - np.eye(2), p)
        err = np.abs(proj - ndi.map_coordinates(proj, coords, order=1)).sum()
        if best is None or err < best[0]:
            best = (err, coords)
    return best[1]


def baseline_dice(img, mask, gt, vox):
    total, out = gt.sum(), {}
    for e in [0, 2, 4, 6]:
        m = ndi.binary_erosion(mask, structure=np.ones((3, 3, 1)), iterations=e) if e else mask
        for t in [45, 49, 53, 57]:
            lab, n = ndi.label(m & (img >= t) & (img <= 100))
            size = np.bincount(lab.ravel(), minlength=n + 1)[1:]
            hit = np.bincount(lab[gt], minlength=n + 1)[1:]
            for v in MIN_ML:
                keep = size * vox >= v
                out[(e, t, v)] = 2 * hit[keep].sum() / max(size[keep].sum() + total, 1)
    return np.array([out[k] for k in BASE_GRID])


def prepare(name):
    path = CACHE / (name.split(".nii")[0] + ".npz")
    if path.exists():
        return path
    hu, _, mask, zooms = masks(name)
    labels = np.rint(np.asanyarray(nib.load(f"{ROOT}/ground truths/{name}").dataobj)).astype(np.uint8)
    gt = load_mask(name)
    vox = float(np.prod(zooms) / 1000)
    box = ndi.find_objects(mask.astype(np.uint8))[0]
    s1full = ndi.gaussian_filter(hu, sigma=(1, 1, 0))
    base = baseline_dice(s1full[box], mask[box], gt[box], vox)

    h, m = hu[box].astype(np.float64), mask[box]
    s1 = s1full[box]
    mean5 = ndi.uniform_filter(h, size=(5, 5, 1))
    std5 = np.sqrt(np.maximum(ndi.uniform_filter(h * h, size=(5, 5, 1)) - mean5 ** 2, 0))
    mean15 = ndi.uniform_filter(h, size=(15, 15, 1))
    dist = np.full(h.shape, 100, dtype=np.float32)
    sym = np.zeros(h.shape, dtype=np.float32)
    s3 = ndi.gaussian_filter(h, sigma=(3, 3, 0))
    coords = mirror_coords(m)
    full = hu[box]
    for k in range(h.shape[2]):
        head = largest(ndi.binary_opening(full[:, :, k] > -200, iterations=2))
        bone = (full[:, :, k] > 200) & head
        if bone.any():
            dist[:, :, k] = ndi.distance_transform_edt(~bone, sampling=zooms[:2])
        other = ndi.map_coordinates(s3[:, :, k], coords, order=1)
        valid = ndi.map_coordinates(m[:, :, k].astype(float), coords, order=1) > 0.99
        sym[:, :, k] = np.where(m[:, :, k] & valid, s1[:, :, k] - other, 0)

    idx = np.flatnonzero(m)
    X = np.stack([f.ravel()[idx] for f in (s1, mean5, std5, mean15, dist, sym)], axis=1)
    sdh = hu[labels == 5]
    np.savez(path, X=X.astype(np.float16), y=labels[box].ravel()[idx], idx=idx, shape=m.shape,
             vox=vox, total=gt.sum(), base=base,
             label_total=np.bincount(labels[gt], minlength=6),
             hypo=bool(sdh.size and np.median(sdh) < 40))
    return path


def train_rf(names, cols):
    rng = np.random.default_rng(42)
    X, y = [], []
    for name in names:
        d = np.load(files[name])
        lab = d["y"]
        for ids, n in ((np.flatnonzero(lab > 0), 1000), (np.flatnonzero(lab == 0), 2000)):
            pick = rng.choice(ids, min(n, ids.size), replace=False)
            X.append(d["X"][pick][:, cols].astype(np.float32))
            y.append(lab[pick] > 0)
    rf = RandomForestClassifier(n_estimators=TREES, max_depth=20, min_samples_leaf=50,
                                max_features="sqrt", n_jobs=-1, random_state=42)
    return rf.fit(np.concatenate(X), np.concatenate(y))


def scan_eval(rf, name, cols, settings):
    """Return {setting: (dice, sensitivity, precision, per-label sensitivity)}."""
    d = np.load(files[name])
    idx, y, vox, total = d["idx"], d["y"], float(d["vox"]), float(d["total"])
    p = rf.predict_proba(d["X"][:, cols].astype(np.float32))[:, 1]
    vol = np.zeros(tuple(d["shape"]), dtype=bool)
    out = {}
    for t in sorted({s[0] for s in settings}):
        vol.ravel()[:] = False
        vol.ravel()[idx[p >= t]] = True
        lab, n = ndi.label(vol)
        comp = lab.ravel()[idx]
        size = np.bincount(comp, minlength=n + 1) * vox
        for v in [s[1] for s in settings if s[0] == t]:
            keep = size >= v
            keep[0] = False
            pred = keep[comp]
            tp = (pred & (y > 0)).sum()
            found = np.bincount(y[pred], minlength=6)
            lt = d["label_total"]
            out[(t, v)] = (2 * tp / max(pred.sum() + total, 1), tp / max(total, 1),
                           tp / max(pred.sum(), 1),
                           [found[c] / lt[c] if lt[c] else np.nan for c in range(1, 6)])
    return out


with open("splits.csv") as f:
    rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
if QUICK:
    rows = rows[:15]
patient = {r["file"]: r["patient"] for r in rows}

files = {}
for i, name in enumerate(patient, 1):
    files[name] = prepare(name)
    print(f"features {i}/{len(patient)}", flush=True)

ids = np.random.default_rng(42).permutation(sorted(set(patient.values())))
results = []
tag = "quick_" if QUICK else ""
for k, test_ids in enumerate(np.array_split(ids, 5), 1):
    test = [n for n in patient if patient[n] in set(test_ids)]
    train = [n for n in patient if n not in test]
    assert not {patient[n] for n in train} & {patient[n] for n in test}

    # inner split (patients of this training fold only) to choose threshold and min size
    inner = np.random.default_rng(k).permutation(sorted({patient[n] for n in train}))
    held = set(inner[:max(1, len(inner) // 5)])
    in_val = [n for n in train if patient[n] in held]
    in_train = [n for n in train if patient[n] not in held]

    best_base = int(np.mean([np.load(files[n])["base"] for n in train], axis=0).argmax())
    for n in test:
        results.append(dict(fold=k, method="threshold", file=n, patient=patient[n],
                            dice=float(np.load(files[n])["base"][best_base])))

    for method, cols in SETS.items():
        grid = [(float(t), v) for t in PROBS for v in MIN_ML]
        rf = train_rf(in_train, cols)
        scores = [scan_eval(rf, n, cols, grid) for n in in_val]
        best = max(grid, key=lambda s: np.mean([sc[s][0] for sc in scores]))
        rf = train_rf(train, cols)
        for n in test:
            dice, sens, prec, per = scan_eval(rf, n, cols, [best])[best]
            results.append(dict(fold=k, method=method, file=n, patient=patient[n],
                                dice=dice, sens=sens, prec=prec, t=round(best[0], 2), min_ml=best[1],
                                hypo=int(np.load(files[n])["hypo"]),
                                **{f"sens_l{c}": per[c - 1] for c in range(1, 6)}))
        print(f"fold {k} {method}: done", flush=True)

    keys = ["fold", "method", "file", "patient", "dice", "sens", "prec", "t", "min_ml", "hypo"]
    keys += [f"sens_l{c}" for c in range(1, 6)]
    with open(f"{tag}rf_scan_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(results)

methods = ["threshold"] + list(SETS)
by = {m: {r["file"]: r for r in results if r["method"] == m} for m in methods}
print(f"\nScans: {len(patient)}")
for m in methods:
    d = [r["dice"] for r in by[m].values()]
    line = f"{m:10s} Dice mean {np.mean(d):.4f} median {np.median(d):.4f}"
    if m != "threshold":
        v = list(by[m].values())
        line += f" | sens {np.mean([r['sens'] for r in v]):.3f} prec {np.mean([r['prec'] for r in v]):.3f}"
    print(line)

print("\nMean sensitivity per label (scans containing it): EDH IPH IVH SAH SDH | hypodense SDH (n)")
for m in SETS:
    v = list(by[m].values())
    per = " ".join(f"{np.nanmean([r[f'sens_l{c}'] for r in v]):.3f}" for c in range(1, 6))
    hypo = [r["sens_l5"] for r in v if r["hypo"]]
    print(f"{m:10s} {per} | {np.mean(hypo) if hypo else float('nan'):.3f} ({len(hypo)})")

print("\nPaired differences in Dice (per patient):")
for a, b in (("all", "threshold"), ("hu+local", "hu"), ("+dist", "hu+local"), ("+sym", "hu+local"),
             ("all", "+sym"), ("all", "+dist")):
    pat = {}
    for n in patient:
        pat.setdefault(patient[n], []).append(by[a][n]["dice"] - by[b][n]["dice"])
    diff = np.array([np.mean(v) for v in pat.values()])
    p = wilcoxon(diff).pvalue if diff.any() else 1.0
    print(f"{a} - {b}: {diff.mean():+.4f} (p = {p:.3g})")