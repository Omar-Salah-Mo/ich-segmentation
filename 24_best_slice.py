import csv
from pathlib import Path
exec(Path("17_rf.py").read_text().split('with open("splits.csv") as f:')[0])

res = {r["file"]: r for r in csv.DictReader(open("rf_scan_results.csv")) if r["method"] == "all"}
order = [s["file"] for s in csv.DictReader(open("splits.csv")) if s["split"] == "train"]
files = {n: prepare(n) for n in order}
hit, ratio, chance, none = [], [], [], 0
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
        a = keep[lab].sum(axis=(0, 1))              # predicted area per slice
        mask = masks(name)[2]
        box = ndi.find_objects(mask.astype(np.uint8))[0]
        g = load_mask(name).sum(axis=(0, 1))        # true area, used only for scoring
        chance.append((g > 0).mean())
        if a.max() == 0:
            none += 1
            hit.append(False); ratio.append(0.0)
            continue
        z = box[2].start + int(a.argmax())
        hit.append(g[z] > 0); ratio.append(g[z] / g.max())
    print("fold", k, "done", flush=True)

print(f"scans: {len(hit)} | no prediction: {none}")
print(f"chosen slice has bleed: {sum(hit)} = {np.mean(hit):.3f} (random slice: {np.mean(chance):.3f})")
print(f"true bleed area in chosen slice / largest: median {np.median(ratio):.2f}")
