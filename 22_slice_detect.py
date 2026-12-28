import csv
from pathlib import Path
exec(Path("17_rf.py").read_text().split('with open("splits.csv") as f:')[0])

res = {r["file"]: r for r in csv.DictReader(open("rf_scan_results.csv")) if r["method"] == "all"}
order = [s["file"] for s in csv.DictReader(open("splits.csv")) if s["split"] == "train"]
files = {n: prepare(n) for n in order}
tp = fn = fp = tn = 0
worst = 0.0
for k in sorted({r["fold"] for r in res.values()}):
    rf = train_rf([n for n in order if res[n]["fold"] != k], SETS["all"])
    for name in [n for n in order if res[n]["fold"] == k]:
        r, d = res[name], np.load(files[name])
        p = rf.predict_proba(d["X"][:, SETS["all"]].astype(np.float32))[:, 1]
        vol = np.zeros(tuple(d["shape"]), dtype=bool)
        vol.ravel()[d["idx"][p >= float(r["t"])]] = True
        lab, n = ndi.label(vol)
        keep = np.bincount(lab.ravel(), minlength=n + 1) * float(d["vox"]) >= float(r["min_ml"])
        keep[0] = False
        mask = masks(name)[2]
        pred = np.zeros(mask.shape, dtype=bool)
        pred[ndi.find_objects(mask.astype(np.uint8))[0]] = keep[lab]
        gt = load_mask(name)
        dice = 2 * (pred & gt).sum() / max(pred.sum() + gt.sum(), 1)
        worst = max(worst, abs(dice - float(r["dice"])))
        t, q = gt.any(axis=(0, 1)), pred.any(axis=(0, 1))
        tp += (t & q).sum(); fn += (t & ~q).sum()
        fp += (~t & q).sum(); tn += (~t & ~q).sum()
    print("fold", k, "done", flush=True)

print(f"max Dice difference vs csv: {worst:.4f}")
print(f"slices with bleed: {tp + fn} | without: {tn + fp}")
print(f"TP {tp} FN {fn} FP {fp} TN {tn}")
print(f"sensitivity {tp / (tp + fn):.3f} | specificity {tn / (tn + fp):.3f}")
