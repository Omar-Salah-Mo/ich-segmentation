exec(open("17_rf.py").read().split('with open("splits.csv") as f:')[0])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("splits.csv")))
patient = {r["file"]: r["patient"] for r in rows}
nsl = {n: nib.load(f"{ROOT}/ground truths/{n}").shape[2] for n in patient}

target = {k: f * sum(nsl.values()) for k, f in (("train", .6), ("val", .2), ("test", .2))}
split = {k: [] for k in target}
have = {k: 0 for k in target}
for q in np.random.default_rng(42).permutation(sorted(set(patient.values()))):
    group = [n for n in patient if patient[n] == q]
    k = max(target, key=lambda s: (target[s] - have[s]) / target[s])
    split[k] += group
    have[k] += sum(nsl[n] for n in group)
for k in split:
    print(k, "| patients", len({patient[n] for n in split[k]}), "| scans", len(split[k]), "| slices", have[k])

files = {n: prepare(n) for n in patient}
rf = train_rf(split["train"], SETS["all"])

def run(n):
    hu, _, mask, zooms = masks(n)
    d = np.load(files[n])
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
    return hu, load_mask(n).astype(bool), pred

def dice(a, b):
    return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)

out = []
for part in ("val", "test"):
    ds, c = [], np.zeros(4, int)
    for i, n in enumerate(split[part], 1):
        _, gt, pred = run(n)
        ds.append(dice(pred, gt))
        t, s = gt.any(axis=(0, 1)), pred.any(axis=(0, 1))
        c += [(t & s).sum(), (t & ~s).sum(), (~t & s).sum(), (~t & ~s).sum()]
        out.append((part, n, nsl[n], float(ds[-1])))
        print(part, i, "/", len(split[part]), flush=True)
    print(f"RESULT {part}: Dice {np.mean(ds):.3f} +- {np.std(ds, ddof=1):.3f} | slices TP {c[0]} FN {c[1]} FP {c[2]} TN {c[3]}")

with open("resplit_metrics.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["split", "file", "slices", "dice"])
    w.writerows(out)

best = sorted([r for r in out if r[0] == "test"], key=lambda r: r[3])
fig, axes = plt.subplots(3, 3, figsize=(10, 10.5))
for row, label, r in zip(axes, ("Best", "Median", "Worst"), (best[-1], best[len(best) // 2], best[0])):
    hu, gt, pred = run(r[1])
    k = int(gt.sum(axis=(0, 1)).argmax())
    for ax, title, m, color in zip(row, ("CT", "Ground truth", "Prediction"), (None, gt, pred), (None, "lime", "red")):
        ax.imshow(np.rot90(hu[:, :, k]), cmap="gray", vmin=0, vmax=80)
        if m is not None:
            over = np.zeros(np.rot90(m[:, :, k]).shape + (4,))
            over[np.rot90(m[:, :, k])] = matplotlib.colors.to_rgba(color, 0.5)
            ax.imshow(over)
        ax.set_title(f"{label} (Dice {r[3]:.2f}): {title}", fontsize=9)
        ax.axis("off")
plt.tight_layout()
plt.savefig("resplit_figure.png", dpi=200)
print("saved resplit_figure.png")
