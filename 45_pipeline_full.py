exec(open("17_rf.py").read().split('with open("splits.csv") as f:')[0])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

n = "ID_96cd5341_ID_41b80bd3ec.nii.gz"
hu, _, mask, _ = masks(n)
gt = load_mask(n).astype(bool)
pred = np.load(f"preds_val/{n.split('.nii')[0]}.npz")["rf_d150"]
k = int(gt.sum(axis=(0, 1)).argmax())
box = ndi.find_objects(mask.astype(np.uint8))[0]
d = np.load(prepare(n))

def feature(i):
    vol = np.full(tuple(d["shape"]), np.nan, dtype=np.float32)
    vol.ravel()[d["idx"]] = d["X"][:, i]
    full = np.full(mask.shape, np.nan, dtype=np.float32)
    full[box] = vol
    return np.rot90(full[:, :, k])

ct = np.rot90(hu[:, :, k])
brain = np.where(np.rot90(mask[:, :, k]), ct, -1000)
titles = ["3. Gaussian smoothing", "4. Mean 5x5", "5. Std 5x5", "6. Mean 15x15",
          "7. Distance to bone", "8. Symmetry difference"]
panels = [("1. Original CT", ct, None, None), ("2. Skull stripping", brain, None, None)]
panels += [(t, feature(i), None, None) for i, t in enumerate(titles)]
panels += [("9. Result: RF + D150", ct, pred, "red"), ("Ground truth", ct, gt, "lime")]

fig, axes = plt.subplots(2, 5, figsize=(16, 7))
for j, (ax, (title, img, m, color)) in enumerate(zip(axes.ravel(), panels)):
    if 2 <= j <= 7 and j in (4, 6, 7):
        ax.imshow(img, cmap="gray")
    else:
        ax.imshow(img, cmap="gray", vmin=0, vmax=80)
    if m is not None:
        s = np.rot90(m[:, :, k])
        over = np.zeros(s.shape + (4,))
        over[s] = matplotlib.colors.to_rgba(color, 0.5)
        ax.imshow(over)
    ax.set_title(title, fontsize=11)
    ax.axis("off")
plt.tight_layout()
plt.savefig("pipeline_full.png", dpi=200)
print("saved pipeline_full.png")
