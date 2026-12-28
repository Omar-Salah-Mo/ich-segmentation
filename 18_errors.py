import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# load the functions of 17_rf.py without running the experiment again
exec(Path("17_rf.py").read_text().split('with open("splits.csv") as f:')[0])

with open("rf_scan_results.csv") as f:
    res = [r for r in csv.DictReader(f) if r["method"] == "all"]
for r in res:
    d = np.load(prepare(r["file"]))
    r["ml"] = float(d["total"]) * float(d["vox"])

large = sorted((r for r in res if r["ml"] >= 10), key=lambda r: float(r["dice"]))[:6]
hypo = sorted((r for r in res if r["hypo"] == "1" and r not in large),
              key=lambda r: float(r["sens_l5"]))[:3]
chosen = large + hypo
files = {r["file"]: prepare(r["file"]) for r in res}
models = {}

fig, axes = plt.subplots(3, 3, figsize=(13, 13))
for ax in axes.ravel():
    ax.axis("off")
for ax, r in zip(axes.ravel(), chosen):
    name, fold = r["file"], r["fold"]
    if fold not in models:
        models[fold] = train_rf([s["file"] for s in csv.DictReader(open("splits.csv")) if s["split"] == "train" and any(x["file"] == s["file"] and x["fold"] != fold for x in res)], SETS["all"])
    d = np.load(files[name])
    idx, vox = d["idx"], float(d["vox"])
    p = models[fold].predict_proba(d["X"][:, SETS["all"]].astype(np.float32))[:, 1]
    vol = np.zeros(tuple(d["shape"]), dtype=bool)
    vol.ravel()[idx[p >= float(r["t"])]] = True
    lab, n = ndi.label(vol)
    size = np.bincount(lab.ravel(), minlength=n + 1) * vox
    keep = size >= float(r["min_ml"])
    keep[0] = False

    hu, _, mask, _ = masks(name)
    pred = np.zeros(mask.shape, dtype=bool)
    pred[ndi.find_objects(mask.astype(np.uint8))[0]] = keep[lab]
    gt = load_mask(name)
    if r in hypo:
        labels = np.asanyarray(nib.load(f"{ROOT}/ground truths/{name}").dataobj)
        z = int((np.rint(labels) == 5).sum(axis=(0, 1)).argmax())
    else:
        z = int(gt.sum(axis=(0, 1)).argmax())
    dice = 2 * (pred & gt).sum() / max(pred.sum() + gt.sum(), 1)

    ax.imshow(np.rot90(hu[:, :, z]), cmap="gray", vmin=0, vmax=80)
    for m, color in ((gt, "red"), (pred, "lime")):
        if m[:, :, z].any():
            ax.contour(np.rot90(m[:, :, z]), levels=[0.5], colors=color, linewidths=0.8)
    kind = "hypodense SDH" if r in hypo else "large"
    ax.set_title(f"{name[:11]} | {kind} | {r['ml']:.0f} ml\nDice {dice:.3f} (csv {float(r['dice']):.3f})",
                 fontsize=9)
    print(name[:11], "done", flush=True)

plt.tight_layout()
plt.savefig("18_errors.png", dpi=140)
print("Saved: 18_errors.png")