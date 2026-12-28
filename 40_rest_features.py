exec(open("17_rf.py").read().split('with open("splits.csv") as f:')[0])
from skimage.exposure import equalize_adapthist

def glcm(h):
    q = np.minimum(h // 6.25, 15)
    con, hom = np.zeros_like(h), np.zeros_like(h)
    for ax in (0, 1):
        last = np.take(q, [-1], axis=ax)
        d2 = np.diff(q, axis=ax, append=last) ** 2
        con += ndi.uniform_filter(d2, size=(9, 9, 1)) / 2
        hom += ndi.uniform_filter(1 / (1 + d2), size=(9, 9, 1)) / 2
    return [con, hom]

def wavelet(h):
    low, out = h, []
    for step in (1, 2):
        lp = np.zeros(step + 1)
        lp[0], lp[-1] = 0.5, 0.5
        hp = lp.copy()
        hp[-1] = -0.5
        f = lambda x, a, b: ndi.convolve1d(ndi.convolve1d(x, a, axis=0), b, axis=1)
        energy = f(low, lp, hp) ** 2 + f(low, hp, lp) ** 2 + f(low, hp, hp) ** 2
        out.append(np.sqrt(ndi.uniform_filter(energy, size=(5, 5, 1))))
        low = f(low, lp, lp)
    return out

def clahe(h):
    out = np.zeros_like(h)
    for k in range(h.shape[2]):
        if h[:, :, k].max() > 0:
            out[:, :, k] = equalize_adapthist(h[:, :, k] / 100, clip_limit=0.01) * 100
    return [out]

rows = [r for r in csv.DictReader(open("splits.csv")) if r["split"] == "train"]
names = [r["file"] for r in rows]
patient = {r["file"]: r["patient"] for r in rows}
Path("rf_cache_rest").mkdir(exist_ok=True)

files = {}
for i, n in enumerate(names, 1):
    old = np.load(prepare(n))
    new = Path("rf_cache_rest") / (n.split(".nii")[0] + ".npz")
    if not new.exists():
        hu, _, mask, _ = masks(n)
        h = np.clip(hu[ndi.find_objects(mask.astype(np.uint8))[0]], 0, 100).astype(np.float32)
        extra = [f.ravel()[old["idx"]] for fn in (glcm, wavelet, clahe) for f in fn(h)]
        data = {k: old[k] for k in old.files}
        data["X"] = np.column_stack([old["X"]] + extra).astype(np.float16)
        np.savez(new, **data)
    files[n] = new
    print("features", i, "/", len(names), flush=True)

pats = np.array(sorted(set(patient.values())))
folds = np.array_split(np.random.default_rng(42).permutation(pats), 5)
grid = [(t, v) for t in PROBS for v in MIN_ML]
base = [0, 1, 2, 3, 4, 5]
sets = {"all": base, "all+GLCM": base + [6, 7], "all+wavelet": base + [8, 9], "all+CLAHE": base + [10]}
result = {k: {} for k in sets}
for label, cols in sets.items():
    for k, fold in enumerate(folds):
        test_names = [n for n in names if patient[n] in fold]
        rest = np.random.default_rng(k).permutation(pats[~np.isin(pats, fold)])
        inner = rest[:len(rest) // 5]
        fit = [n for n in names if patient[n] not in fold and patient[n] not in inner]
        tune = [n for n in names if patient[n] in inner]
        rf = train_rf(fit, cols)
        ev = [scan_eval(rf, n, cols, grid) for n in tune]
        best = max(grid, key=lambda s: np.mean([x[s][0] for x in ev]))
        rf = train_rf(fit + tune, cols)
        for n in test_names:
            result[label][n] = scan_eval(rf, n, cols, [best])[best][:3]
        print(label, "fold", k + 1, "done", flush=True)

for label, r in result.items():
    d, s, p = np.array([r[n] for n in names]).mean(axis=0)
    print(f"{label}: Dice {d:.4f} | sens {s:.3f} | prec {p:.3f}")
for label in list(sets)[1:]:
    diff = [np.mean([result[label][n][0] - result["all"][n][0] for n in names if patient[n] == q]) for q in pats]
    print(f"{label} gain per patient: {np.mean(diff):+.4f} | p = {wilcoxon(diff).pvalue:.3g}")
