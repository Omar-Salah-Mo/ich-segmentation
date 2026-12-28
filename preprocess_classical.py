import csv, numpy as np, nibabel as nib, matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage import exposure

ROOT = "bhsd/label_192"
rows = list(csv.DictReader(open("splits.csv")))
THRS = np.arange(0.20, 0.81, 0.05)

def load(name):
    img = nib.load(f"{ROOT}/images/{name}")
    hu = np.asarray(img.dataobj, dtype=np.float32)
    gt = np.asarray(nib.load(f"{ROOT}/ground truths/{name}").dataobj) > 0
    return hu, gt, float(np.prod(img.header.get_zooms()[:3])) / 1000

def brain_mask(hu):
    m = np.zeros(hu.shape, bool)
    for k in range(hu.shape[2]):
        bone = hu[:, :, k] > 200
        inside = ndi.binary_fill_holes(ndi.binary_closing(bone, iterations=5)) & ~bone
        m[:, :, k] = ndi.binary_erosion(inside, iterations=3) & (hu[:, :, k] > -10) & (hu[:, :, k] <= 100)
    return m

def preprocess(hu, mask, clahe):
    out = np.zeros(hu.shape, np.float32)
    for k in range(hu.shape[2]):
        x = np.clip((hu[:, :, k] - 20) / 70, 0, 1)      # window 20-90 HU
        x = ndi.median_filter(x, size=3)                # remove noise
        if clahe:
            x = exposure.equalize_adapthist(x, clip_limit=0.01)
        out[:, :, k] = x * mask[:, :, k]
    return out

def segment(x, t, vox):
    p = x > t
    p = ndi.binary_opening(p, structure=ndi.generate_binary_structure(2, 1)[:, :, None])
    lab, _ = ndi.label(p)
    keep = np.bincount(lab.ravel()) * vox >= 0.5         # drop blobs < 0.5 ml
    keep[0] = False
    return keep[lab]

def dice(p, g):
    return 2 * (p & g).sum() / max(p.sum() + g.sum(), 1)

variants = {"window+median": False, "window+median+CLAHE": True}
best = {}
train = [r["file"] for r in rows if r["split"] == "train"]
val = [r["file"] for r in rows if r["split"] == "val"]
sc = {v: np.zeros(len(THRS)) for v in variants}
for i, n in enumerate(train, 1):
    hu, gt, vox = load(n); mask = brain_mask(hu)
    for v, c in variants.items():
        x = preprocess(hu, mask, c)
        sc[v] += [dice(segment(x, t, vox), gt) for t in THRS]
    if i % 10 == 0: print("train", i, flush=True)
for v in variants:
    best[v] = THRS[sc[v].argmax()]

res = {v: [] for v in variants}
det = {v: np.zeros(4, int) for v in variants}   # TP FN FP TN (slices)
for n in val:
    hu, gt, vox = load(n); mask = brain_mask(hu)
    for v, c in variants.items():
        p = segment(preprocess(hu, mask, c), best[v], vox)
        res[v].append(dice(p, gt))
        a, b = p.any(axis=(0, 1)), gt.any(axis=(0, 1))     # detection per slice
        det[v] += [(a & b).sum(), (~a & b).sum(), (a & ~b).sum(), (~a & ~b).sum()]
for v in variants:
    print(f"{v}: threshold {best[v]:.2f} | train Dice {sc[v].max()/len(train):.3f} | val Dice {np.mean(res[v]):.3f}")

for v in variants:
    tp, fn, fp, tn = det[v]
    print(f"{v}: detection TP {tp} FN {fn} FP {fp} TN {tn} | sens {tp / max(tp + fn, 1):.3f} spec {tn / max(tn + fp, 1):.3f}")

hu, gt, vox = load(val[0]); mask = brain_mask(hu)
k = int(gt.sum(axis=(0, 1)).argmax())
v = "window+median+CLAHE"
x = preprocess(hu, mask, True)
panels = [("CT", np.clip(hu[:, :, k], 0, 80)), ("Pre-processed", x[:, :, k]),
          ("Classical result", segment(x, best[v], vox)[:, :, k]), ("Ground truth", gt[:, :, k])]
fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
for ax, (t, im) in zip(axes, panels):
    ax.imshow(np.rot90(im), cmap="gray"); ax.set_title(t); ax.axis("off")
plt.savefig("preprocess.png", dpi=150); plt.show()
