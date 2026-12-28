import csv, numpy as np, nibabel as nib
from scipy import ndimage as ndi
from skimage import exposure, filters, restoration

ROOT = "bhsd/label_192"
rows = list(csv.DictReader(open("splits.csv")))
THRS = np.arange(0.30, 0.99, 0.025)
train = [r["file"] for r in rows if r["split"] == "train"][::4]   # every 4th train scan, to save time
val = [r["file"] for r in rows if r["split"] == "val"]

def equalize(x, mask):
    return exposure.equalize_hist(x, mask=mask) if mask.any() else x

FILTERS = {
    "Baseline": lambda x, m: x,
    "Median": lambda x, m: ndi.median_filter(x, size=3),
    "Gaussian": lambda x, m: ndi.gaussian_filter(x, sigma=1),
    "Bilateral": lambda x, m: restoration.denoise_bilateral(x, sigma_color=0.05, sigma_spatial=2),
    "CLAHE": lambda x, m: exposure.equalize_adapthist(x, clip_limit=0.01),
    "Histogram Eq": equalize,
    "Unsharp Masking": lambda x, m: filters.unsharp_mask(x, radius=1, amount=1),
    "NLM": lambda x, m: restoration.denoise_nl_means(x, h=0.04, patch_size=5, patch_distance=5, fast_mode=True),
}

def load(name):
    img = nib.load(f"{ROOT}/images/{name}")
    hu = np.asarray(img.dataobj, dtype=np.float32)
    gt = np.asarray(nib.load(f"{ROOT}/ground truths/{name}").dataobj) > 0
    n = hu.shape[2]
    hu = hu.reshape(256, 2, 256, 2, n).mean((1, 3))      # 512 -> 256
    gt = gt.reshape(256, 2, 256, 2, n).max((1, 3))
    vox = float(np.prod(img.header.get_zooms()[:3])) * 4 / 1000   # voxel volume in ml
    return hu, gt, vox

def brain_mask(hu):
    m = np.zeros(hu.shape, bool)
    for k in range(hu.shape[2]):
        bone = hu[:, :, k] > 200
        inside = ndi.binary_fill_holes(ndi.binary_closing(bone, iterations=3)) & ~bone
        m[:, :, k] = ndi.binary_erosion(inside, iterations=2) & (hu[:, :, k] > -10) & (hu[:, :, k] <= 100)
    return m

def apply(f, hu, mask):
    out = np.zeros(hu.shape, np.float32)
    for k in range(hu.shape[2]):
        x = np.clip(hu[:, :, k], 0, 80) / 80                # windowing + normalization
        out[:, :, k] = f(x, mask[:, :, k]) * mask[:, :, k]
    return out

def segment(x, t, vox):
    p = x > t
    p = ndi.binary_opening(p, structure=ndi.generate_binary_structure(2, 1)[:, :, None])
    lab, _ = ndi.label(p)
    keep = np.bincount(lab.ravel()) * vox >= 0.5             # drop blobs < 0.5 ml
    keep[0] = False
    return keep[lab]

def dice(p, g):
    return 2 * (p & g).sum() / max(p.sum() + g.sum(), 1)

# 1) choose the best threshold for each filter on train
score = {v: np.zeros(len(THRS)) for v in FILTERS}
for i, name in enumerate(train, 1):
    hu, gt, vox = load(name); mask = brain_mask(hu)
    for v, f in FILTERS.items():
        x = apply(f, hu, mask)
        score[v] += [dice(segment(x, t, vox), gt) for t in THRS]
    print(f"train {i}/{len(train)}", flush=True)
best = {v: THRS[score[v].argmax()] for v in FILTERS}

# 2) score each filter on val
res = {v: [] for v in FILTERS}
for i, name in enumerate(val, 1):
    hu, gt, vox = load(name); mask = brain_mask(hu)
    for v, f in FILTERS.items():
        res[v].append(dice(segment(apply(f, hu, mask), best[v], vox), gt))
    print(f"val {i}/{len(val)}", flush=True)

with open("filters_results.csv", "w") as out:
    out.write("filter,threshold,val_dice,gain_vs_baseline\n")
    base = np.mean(res["Baseline"])
    for v in FILTERS:
        d = np.mean(res[v])
        line = f"{v},{best[v]:.3f},{d:.3f},{d - base:+.3f}"
        out.write(line + "\n"); print(line)