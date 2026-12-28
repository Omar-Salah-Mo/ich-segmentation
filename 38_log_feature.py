exec(open("17_rf.py").read().split('with open("splits.csv") as f:')[0])

rows = [r for r in csv.DictReader(open("splits.csv")) if r["split"] == "train"]
names = [r["file"] for r in rows]
patient = {r["file"]: r["patient"] for r in rows}
Path("rf_cache_log").mkdir(exist_ok=True)

files = {}
for i, n in enumerate(names, 1):
    old = np.load(prepare(n))
    new = Path("rf_cache_log") / (n.split(".nii")[0] + ".npz")
    if not new.exists():
        hu, _, mask, _ = masks(n)
        h = np.clip(hu[ndi.find_objects(mask.astype(np.uint8))[0]], 0, 100).astype(np.float32)
        extra = []
        for s in (1, 3):
            f = np.stack([ndi.gaussian_laplace(h[:, :, k], s) for k in range(h.shape[2])], axis=2)
            extra.append(f.ravel()[old["idx"]])
        data = {k: old[k] for k in old.files}
        data["X"] = np.column_stack([old["X"]] + extra).astype(np.float16)
        np.savez(new, **data)
    files[n] = new
    print("features", i, "/", len(names), flush=True)

pats = np.array(sorted(set(patient.values())))
folds = np.array_split(np.random.default_rng(42).permutation(pats), 5)
grid = [(t, v) for t in PROBS for v in MIN_ML]
sets = {"all": [0, 1, 2, 3, 4, 5], "all+LoG": [0, 1, 2, 3, 4, 5, 6, 7]}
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
diff = [np.mean([result["all+LoG"][n][0] - result["all"][n][0] for n in names if patient[n] == q]) for q in pats]
print(f"LoG gain per patient: {np.mean(diff):+.4f} | p = {wilcoxon(diff).pvalue:.3g}")
