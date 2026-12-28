exec(open("17_rf.py").read().split('with open("splits.csv") as f:')[0])

rows = [r for r in csv.DictReader(open("splits.csv")) if r["split"] == "train"]
names = [r["file"] for r in rows]
patient = {r["file"]: r["patient"] for r in rows}
Path("rf_cache_mix").mkdir(exist_ok=True)

files = {}
for i, n in enumerate(names, 1):
    short = n.split(".nii")[0] + ".npz"
    new = Path("rf_cache_mix") / short
    if not new.exists():
        rest_ = np.load(Path("rf_cache_rest") / short)
        log_ = np.load(Path("rf_cache_log") / short)
        an_ = np.load(Path("rf_cache_aniso") / short)
        assert np.array_equal(rest_["idx"], log_["idx"]) and np.array_equal(rest_["idx"], an_["idx"])
        data = {k: rest_[k] for k in rest_.files}
        data["X"] = np.column_stack([rest_["X"], log_["X"][:, 6:], an_["X"][:, 6:]])
        np.savez(new, **data)
    files[n] = new
    print("mix", i, "/", len(names), flush=True)

pats = np.array(sorted(set(patient.values())))
folds = np.array_split(np.random.default_rng(42).permutation(pats), 5)
grid = [(t, v) for t in PROBS for v in MIN_ML]
sets = {"all": list(range(6)), "all+mix": list(range(14))}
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
diff = [np.mean([result["all+mix"][n][0] - result["all"][n][0] for n in names if patient[n] == q]) for q in pats]
print(f"Mix gain per patient: {np.mean(diff):+.4f} | p = {wilcoxon(diff).pvalue:.3g}")
