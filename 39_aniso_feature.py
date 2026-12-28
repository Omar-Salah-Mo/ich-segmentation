exec(open("17_rf.py").read().split('with open("splits.csv") as f:')[0])

def aniso(h, n_iter=10, kappa=10.0, dt=0.2):
    u = h.copy()
    for _ in range(n_iter):
        total = np.zeros_like(u)
        for ax in (0, 1):
            d = np.diff(u, axis=ax)
            flux = d * np.exp(-(d / kappa) ** 2)
            pad = [(0, 0)] * 3
            pad[ax] = (0, 1)
            total += np.pad(flux, pad)
            pad[ax] = (1, 0)
            total -= np.pad(flux, pad)
        u += dt * total
    return u

rows = [r for r in csv.DictReader(open("splits.csv")) if r["split"] == "train"]
names = [r["file"] for r in rows]
patient = {r["file"]: r["patient"] for r in rows}
Path("rf_cache_aniso").mkdir(exist_ok=True)

files = {}
for i, n in enumerate(names, 1):
    old = np.load(prepare(n))
    new = Path("rf_cache_aniso") / (n.split(".nii")[0] + ".npz")
    if not new.exists():
        hu, _, mask, _ = masks(n)
        h = np.clip(hu[ndi.find_objects(mask.astype(np.uint8))[0]], 0, 100).astype(np.float32)
        data = {k: old[k] for k in old.files}
        data["X"] = np.column_stack([old["X"], aniso(h).ravel()[old["idx"]]]).astype(np.float16)
        np.savez(new, **data)
    files[n] = new
    print("features", i, "/", len(names), flush=True)

pats = np.array(sorted(set(patient.values())))
folds = np.array_split(np.random.default_rng(42).permutation(pats), 5)
grid = [(t, v) for t in PROBS for v in MIN_ML]
sets = {"all": [0, 1, 2, 3, 4, 5], "all+aniso": [0, 1, 2, 3, 4, 5, 6]}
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
diff = [np.mean([result["all+aniso"][n][0] - result["all"][n][0] for n in names if patient[n] == q]) for q in pats]
print(f"Aniso gain per patient: {np.mean(diff):+.4f} | p = {wilcoxon(diff).pvalue:.3g}")
