exec(open("17_rf.py").read().split('with open("splits.csv") as f:')[0])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("final_test_metrics.csv") as f:
    res = sorted(csv.DictReader(f), key=lambda r: float(r["rf_d150_dice"]))
picks = [("Best", res[-1]), ("Median", res[len(res) // 2]), ("Worst", res[0])]

fig, axes = plt.subplots(3, 3, figsize=(10, 10.5))
for row, (label, r) in zip(axes, picks):
    n = r["file"]
    hu = masks(n)[0]
    gt = load_mask(n).astype(bool)
    pred = np.load(f"preds_test/{n.split('.nii')[0]}.npz")["rf_d150"]
    dice = 2 * (pred & gt).sum() / max(pred.sum() + gt.sum(), 1)
    assert abs(dice - float(r["rf_d150_dice"])) < 1e-6
    k = int(gt.sum(axis=(0, 1)).argmax())
    img = np.rot90(hu[:, :, k])
    panels = [("CT", None, None), ("Ground truth", gt, "lime"), ("RF+D150", pred, "red")]
    for ax, (title, m, color) in zip(row, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=80)
        if m is not None:
            s = np.rot90(m[:, :, k])
            over = np.zeros(s.shape + (4,))
            over[s] = matplotlib.colors.to_rgba(color, 0.5)
            ax.imshow(over)
        ax.set_title(f"{label} (scan Dice {dice:.2f}): {title}", fontsize=9)
        ax.axis("off")
    print(label, n, "slice", k, "Dice", round(float(dice), 3))
plt.tight_layout()
plt.savefig("figure_test.png", dpi=200)
print("saved figure_test.png")
