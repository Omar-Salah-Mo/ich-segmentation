import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

exec(Path("17_rf.py").read_text().split('with open("splits.csv") as f:')[0])

res = [r for r in csv.DictReader(open("rf_scan_results.csv")) if r["method"] == "all"]
med = np.median([float(r["dice"]) for r in res])
r = min(res, key=lambda x: abs(float(x["dice"]) - med))
name = r["file"]

fold = {x["file"]: x["fold"] for x in res}
train = [s["file"] for s in csv.DictReader(open("splits.csv"))
         if s["split"] == "train" and fold[s["file"]] != r["fold"]]
files = {n: prepare(n) for n in train + [name]}
rf = train_rf(train, SETS["all"])

hu, _, mask, zooms = masks(name)
gt = load_mask(name)
vox = np.prod(zooms) / 1000

def clean(b, min_ml):
    lab, n = ndi.label(b)
    keep = np.bincount(lab.ravel(), minlength=n + 1) * vox >= min_ml
    keep[0] = False
    return keep[lab]

gauss = ndi.gaussian_filter(hu, sigma=(1, 1, 0))
er = ndi.binary_erosion(mask, structure=np.ones((3, 3, 1)), iterations=6)
base = clean(er & (gauss >= 49) & (gauss <= 100), 0.5)

d = np.load(files[name])
p = rf.predict_proba(d["X"][:, SETS["all"]].astype(np.float32))[:, 1]
vol = np.zeros(tuple(d["shape"]), dtype=bool)
vol.ravel()[d["idx"][p >= float(r["t"])]] = True
pred = np.zeros(mask.shape, dtype=bool)
pred[ndi.find_objects(mask.astype(np.uint8))[0]] = clean(vol, float(r["min_ml"]))

z = int(gt.sum(axis=(0, 1)).argmax())
s = hu[:, :, z]
dice = lambda a: 2 * (a & gt).sum() / max(a.sum() + gt.sum(), 1)
panels = [("Original", s, None),
          ("Median 3x3", ndi.median_filter(s, 3), None),
          ("Median 5x5", ndi.median_filter(s, 5), None),
          ("Gaussian", gauss[:, :, z], None),
          ("Brain mask", np.where(mask[:, :, z], s, 0), None),
          ("Ground truth", s, gt),
          (f"Threshold (Dice {dice(base):.2f})", s, base),
          (f"Random Forest (Dice {dice(pred):.2f})", s, pred)]

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, (title, img, m) in zip(axes.ravel(), panels):
    ax.imshow(np.rot90(img), cmap="gray", vmin=0, vmax=80)
    if m is not None and m[:, :, z].any():
        ax.contour(np.rot90(m[:, :, z]), levels=[0.5], colors="red" if m is gt else "lime", linewidths=1)
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.savefig("20_figure.png", dpi=150)
print(name[:11], "| csv Dice", r["dice"], "| Saved: 20_figure.png")
