import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
exec(Path("17_rf.py").read_text().split('with open("splits.csv") as f:')[0])

res = {r["file"]: r for r in csv.DictReader(open("rf_scan_results.csv")) if r["method"] == "all"}
order = [s["file"] for s in csv.DictReader(open("splits.csv")) if s["split"] == "train"]
files = {n: prepare(n) for n in order}
wrong = []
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
        pred = keep[lab]
        a = pred.sum(axis=(0, 1))
        if a.max() == 0:
            continue
        hu, _, mask, _ = masks(name)
        box = ndi.find_objects(mask.astype(np.uint8))[0]
        i = int(a.argmax())
        z = box[2].start + i
        if load_mask(name)[:, :, z].any():
            continue
        full = np.zeros(mask.shape[:2], dtype=bool)
        full[box[0], box[1]] = pred[:, :, i]
        wrong.append((name, z, hu[:, :, z].copy(), full))
    print("fold", k, "done", flush=True)

pick = np.random.default_rng(42).choice(len(wrong), min(9, len(wrong)), replace=False)
fig, axes = plt.subplots(3, 3, figsize=(13, 13))
for ax in axes.ravel():
    ax.axis("off")
for ax, j in zip(axes.ravel(), pick):
    name, z, img, m = wrong[j]
    ax.imshow(np.rot90(img), cmap="gray", vmin=0, vmax=80)
    ax.contour(np.rot90(m), levels=[0.5], colors="lime", linewidths=1)
    ax.set_title(f"{name[:11]} | slice {z}", fontsize=10)
plt.tight_layout()
plt.savefig("25_wrong_slices.png", dpi=140)
print(f"wrong scans: {len(wrong)} | Saved: 25_wrong_slices.png")
