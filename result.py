import sys, joblib
exec(open("17_rf.py").read().split('with open("splits.csv") as f:')[0])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("splits.csv")))
n = sys.argv[1] if len(sys.argv) > 1 else "ID_96cd5341_ID_41b80bd3ec.nii.gz"

model = Path("final_model.joblib")
if model.exists():
    rf = joblib.load(model)
else:
    print("training the model (first time only)...", flush=True)
    files = {r["file"]: prepare(r["file"]) for r in rows if r["split"] == "train"}
    rf = train_rf([r["file"] for r in rows if r["split"] == "train"], SETS["all"])
    joblib.dump(rf, model)

hu, _, mask, zooms = masks(n)
d = np.load(prepare(n))
p = rf.predict_proba(d["X"][:, SETS["all"]].astype(np.float32))[:, 1]
vol = np.zeros(tuple(d["shape"]), dtype=bool)
vol.ravel()[d["idx"][p >= 0.8]] = True
lab, _ = ndi.label(vol)
keep = np.bincount(lab.ravel()) * float(d["vox"]) >= 0.5
keep[0] = False
pred = np.zeros(mask.shape, dtype=bool)
pred[ndi.find_objects(mask.astype(np.uint8))[0]] = keep[lab]
top = np.flatnonzero(mask.any(axis=(0, 1))).max()
pred &= ((top - np.arange(mask.shape[2])) * float(zooms[2]) <= 150)[None, None, :]

gt = load_mask(n).astype(bool)
dice = 2 * (pred & gt).sum() / max(pred.sum() + gt.sum(), 1)
ml = pred.sum() * float(d["vox"])
k = int(pred.sum(axis=(0, 1)).argmax()) if pred.any() else mask.shape[2] // 2

print("Scan:", n)
print("Hemorrhage detected:", "YES" if pred.any() else "NO")
print(f"Predicted volume: {ml:.1f} ml | slices with bleeding: {int(pred.any(axis=(0, 1)).sum())} of {pred.shape[2]}")
print(f"Dice with ground truth: {dice:.3f}")

fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
for ax, (title, m, color) in zip(axes, (("Original CT", None, None), ("Result", pred, "red"), ("Ground truth", gt, "lime"))):
    ax.imshow(np.rot90(hu[:, :, k]), cmap="gray", vmin=0, vmax=80)
    if m is not None:
        s = np.rot90(m[:, :, k])
        over = np.zeros(s.shape + (4,))
        over[s] = matplotlib.colors.to_rgba(color, 0.5)
        ax.imshow(over)
    ax.set_title(title)
    ax.axis("off")
plt.suptitle(f"Slice {k} | volume {ml:.1f} ml | scan Dice {dice:.2f}")
plt.tight_layout()
plt.savefig("result.png", dpi=150)