import csv, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prep import load_mask
from skull import masks

N = int(sys.argv[1]) if len(sys.argv) > 1 else 19
val = [r["file"] for r in csv.DictReader(open("splits.csv")) if r["split"] == "val"][:N]
out = Path("show_results")
out.mkdir(exist_ok=True)
TP = FN = FP = TN = 0
dices = []
for i, n in enumerate(val, 1):
    hu = masks(n)[0]
    gt = load_mask(n).astype(bool)
    pred = np.load(f"preds_val/{n.split('.nii')[0]}.npz")["rf_d150"]

    # detection (per slice) and segmentation (Dice)
    truth, said = gt.any(axis=(0, 1)), pred.any(axis=(0, 1))
    TP += (truth & said).sum()
    FN += (truth & ~said).sum()
    FP += (~truth & said).sum()
    TN += (~truth & ~said).sum()
    dices.append(2 * (gt & pred).sum() / max(gt.sum() + pred.sum(), 1))

    # filters on the slice with the most bleeding
    z = int(gt.sum(axis=(0, 1)).argmax())
    img = np.clip(np.rot90(hu[:, :, z]), 0, 80).astype(float)
    top = [("Original", img),
           ("Gaussian (smoothing)", ndi.gaussian_filter(img, 1)),
           ("Median", ndi.median_filter(img, 3)),
           ("Laplacian", ndi.gaussian_laplace(img, 1)),
           ("Sharpening", np.clip(img + 1.5 * (img - ndi.gaussian_filter(img, 2)), 0, 80))]
    fig, ax = plt.subplots(2, 5, figsize=(18, 8))
    for a, (title, x) in zip(ax[0], top):
        a.imshow(x, cmap="gray")
        a.set_title(title)
    for a, title, m in zip(ax[1], ["Ground truth", "Model result"], [gt, pred]):
        a.imshow(img, cmap="gray")
        if m[:, :, z].any():
            a.contour(np.rot90(m[:, :, z]), levels=[0.5], colors="red")
        a.set_title(title)
    for a in ax.ravel():
        a.axis("off")
    fig.savefig(out / (n.split(".nii")[0] + ".png"), dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"{i}/{len(val)} Dice {dices[-1]:.3f}", flush=True)

print(f"\nSegmentation: mean Dice {np.mean(dices):.3f}")
print(f"Detection: sensitivity {TP / (TP + FN):.3f} | specificity {TN / (TN + FP):.3f}")
