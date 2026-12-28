"""Save validation samples (CT | ground truth | prediction) from the multi-window U-Net.
Needs: bhsd/label_192, splits.csv, unet_mw_best.pt. Runs on GPU or CPU. No training."""
import csv, os, numpy as np, nibabel as nib, torch, torch.nn as nn, torch.nn.functional as F, matplotlib.pyplot as plt

ROOT = "bhsd/label_192"
WINDOWS = [(0, 80), (-20, 180), (-800, 2000)]
dev = "cuda" if torch.cuda.is_available() else "cpu"

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU())

class UNet(nn.Module):
    def __init__(self, c=(32, 64, 128, 256, 512)):
        super().__init__()
        self.down = nn.ModuleList([block(i, o) for i, o in zip((3,) + c[:-1], c)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[k], c[k-1], 2, 2) for k in (4, 3, 2, 1)])
        self.dec = nn.ModuleList([block(2 * c[k-1], c[k-1]) for k in (4, 3, 2, 1)])
        self.out = nn.Conv2d(c[0], 1, 1)
    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else F.max_pool2d(x, 2)); skips.append(x)
        for up, dec, s in zip(self.up, self.dec, skips[-2::-1]):
            x = dec(torch.cat([up(x), s], 1))
        return self.out(x)

net = UNet().to(dev)
net.load_state_dict(torch.load("unet_mw_best.pt", map_location=dev)); net.eval()

def predict(name):
    hu = np.asarray(nib.load(f"{ROOT}/images/{name}").dataobj, dtype=np.float32).transpose(2, 0, 1)
    gt = (np.asarray(nib.load(f"{ROOT}/ground truths/{name}").dataobj) > 0).transpose(2, 0, 1)
    n = len(hu)
    x = np.stack([((np.clip(hu, lo, hi) - lo) / (hi - lo) * 255).reshape(n, 256, 2, 256, 2).mean((2, 4)).astype(np.uint8)
                  for lo, hi in WINDOWS], 1)
    out = []
    with torch.no_grad():
        for i in range(0, n, 8):
            y = net(torch.from_numpy(x[i:i+8]).to(dev).float() / 255)
            out.append((F.interpolate(y, size=(512, 512), mode="bilinear")[:, 0] > 0).cpu().numpy())
    return hu, gt, np.concatenate(out)

val = [r["file"] for r in csv.DictReader(open("splits.csv")) if r["split"] == "val"]
scores = []
for name in val:
    _, g, p = predict(name)
    scores.append((2 * (p & g).sum() / max(p.sum() + g.sum(), 1), name))
    print(f"{len(scores)}/{len(val)} Dice {scores[-1][0]:.3f}", flush=True)
print(f"Mean val Dice: {np.mean([s for s, _ in scores]):.3f} (expected about 0.603)")

scores.sort()
os.makedirs("samples", exist_ok=True)
for tag, (d, name) in (("worst", scores[0]), ("median", scores[len(scores) // 2]), ("best", scores[-1])):
    hu, g, p = predict(name)
    k = int(g.sum((1, 2)).argmax())  # slice with the largest true bleed
    img = np.rot90(np.clip(hu[k], 0, 80))
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.3))
    for a, title, m in zip(ax, ("CT (0-80 HU)", "Ground truth", "Prediction"), (None, g[k], p[k])):
        a.imshow(img, cmap="gray"); a.set_title(title); a.axis("off")
        if m is not None:
            a.imshow(np.ma.masked_where(~np.rot90(m), np.rot90(m)), cmap="autumn", alpha=0.5)
    fig.suptitle(f"Validation, {tag} scan, Dice {d:.3f}")
    fig.tight_layout(); fig.savefig(f"samples/val_{tag}.png", dpi=150); plt.close(fig)
print("Saved in samples/")
