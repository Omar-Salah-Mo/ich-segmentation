exec(open("17_rf.py").read().split('with open("splits.csv") as f:')[0])

rows = [r for r in csv.DictReader(open("splits.csv")) if r["split"] == "train"]
names = [r["file"] for r in rows]
patient = {r["file"]: r["patient"] for r in rows}
files = {n: prepare(n) for n in names}
pats = np.array(sorted(set(patient.values())))
folds = np.array_split(np.random.default_rng(42).permutation(pats), 5)
LOWS = [0.8, 0.6, 0.5, 0.4]
res = {low: {} for low in LOWS}

for k, fold in enumerate(folds):
    rf = train_rf([n for n in names if patient[n] not in fold], SETS["all"])
    for n in [n for n in names if patient[n] in fold]:
        _, _, mask, zooms = masks(n)
        gt = load_mask(n).astype(bool)
        d = np.load(files[n])
        p = np.zeros(tuple(d["shape"]), dtype=np.float32)
        p.ravel()[d["idx"]] = rf.predict_proba(d["X"][:, SETS["all"]].astype(np.float32))[:, 1]
        box = ndi.find_objects(mask.astype(np.uint8))[0]
        top = np.flatnonzero(mask.any(axis=(0, 1))).max()
        ok = (top - np.arange(mask.shape[2])) * float(zooms[2]) <= 150
        for low in LOWS:
            lab, _ = ndi.label(p >= low)
            grown = np.isin(lab, np.unique(lab[p >= 0.8])) & (lab > 0)
            lab, _ = ndi.label(grown)
            keep = np.bincount(lab.ravel()) * float(d["vox"]) >= 0.5
            keep[0] = False
            pred = np.zeros(gt.shape, dtype=bool)
            pred[box] = keep[lab]
            pred &= ok[None, None, :]
            res[low][n] = 2 * (pred & gt).sum() / max(pred.sum() + gt.sum(), 1)
    print("fold", k + 1, "done", flush=True)

for low in LOWS:
    print(f"low={low}: Dice {np.mean([res[low][n] for n in names]):.4f}")
for low in LOWS[1:]:
    diff = [np.mean([res[low][n] - res[0.8][n] for n in names if patient[n] == q]) for q in pats]
    print(f"low={low} gain: {np.mean(diff):+.4f} | p = {wilcoxon(diff).pvalue:.3g}")
