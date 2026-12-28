exec(open("17_rf.py").read().split('with open("splits.csv") as f:')[0])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

names = [r["file"] for r in csv.DictReader(open("splits.csv")) if r["split"] == "val"]

def pred_of(n):
    return np.load(f"preds_val/{n.split('.nii')[0]}.npz")["rf_d150"]

scored = []
for n in names:
    gt, p = load_mask(n).astype(bool), pred_of(n)
    scored.append((2 * (p & gt).sum() / max(p.sum() + gt.sum(), 1), n))
d, n = sorted(scored)[len(scored) // 2]

hu, _, mask, _ = masks(n)
gt, pred = load_mask(n).astype(bool), pred_of(n)
k = int(gt.sum(axis=(0, 1)).argmax())
ct = np.rot90(hu[:, :, k])
brain = np.where(np.rot90(mask[:, :, k]), ct, -1000)

panels = [("1. Input CT", ct, None, None),
          ("2. Skull stripping", brain, None, None),
          ("3. RF + D150", ct, pred, "red"),
          ("Ground truth", ct, gt, "lime")]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.9))
for ax, (title, img, m, color) in zip(axes, panels):
    ax.imshow(img, cmap="gray", vmin=0, vmax=80)
    if m is not None:
        s = np.rot90(m[:, :, k])
        over = np.zeros(s.shape + (4,))
        over[s] = matplotlib.colors.to_rgba(color, 0.5)
        ax.imshow(over)
    ax.set_title(title, fontsize=11)
    ax.axis("off")
plt.tight_layout()
plt.savefig("pipeline_figure.png", dpi=200)
print("saved | scan", n, "| slice", k, "| scan Dice", round(float(d), 3))
