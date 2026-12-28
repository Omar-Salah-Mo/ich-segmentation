import csv
from pathlib import Path
exec(Path("17_rf.py").read_text().split('with open("splits.csv") as f:')[0])

res = {r["file"]: r for r in csv.DictReader(open("rf_scan_results.csv")) if r["method"] == "all"}
order = [s["file"] for s in csv.DictReader(open("splits.csv")) if s["split"] == "train"]
files = {n: prepare(n) for n in order}
out = {m: dict(c=np.zeros(4, int), dice=[], hit=0) for m in ("before", "after D=150")}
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
        _, _, mask, zooms = masks(name)
        pred = np.zeros(mask.shape, dtype=bool)
        pred[ndi.find_objects(mask.astype(np.uint8))[0]] = keep[lab]
        top = np.flatnonzero(mask.any(axis=(0, 1))).max()
        low = (top - np.arange(mask.shape[2])) * float(zooms[2]) > 150
        gt = load_mask(name)
        t = gt.any(axis=(0, 1))
        for m, o in out.items():
            if m != "before":
                pred[:, :, low] = False
            a = pred.sum(axis=(0, 1))
            q = a > 0
            o["c"] += [(t & q).sum(), (t & ~q).sum(), (~t & q).sum(), (~t & ~q).sum()]
            o["dice"].append(2 * (pred & gt).sum() / max(pred.sum() + gt.sum(), 1))
            o["hit"] += bool(a.max() > 0 and t[a.argmax()])
    print("fold", k, "done", flush=True)

for m, o in out.items():
    tp, fn, fp, tn = o["c"]
    print(f"{m}: TP {tp} FN {fn} FP {fp} TN {tn} | sens {tp/(tp+fn):.3f} spec {tn/(tn+fp):.3f} "
          f"| mean Dice {np.mean(o['dice']):.4f} | key slice {o['hit']}/{len(order)}")
