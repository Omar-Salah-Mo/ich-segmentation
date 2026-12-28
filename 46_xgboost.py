# XGBoost vs Random Forest: same 6 features, same sampling, train CV then val (test is never touched)
exec(open("17_rf.py").read().split('with open("splits.csv") as f:')[0])
from xgboost import XGBClassifier
from scipy.stats import wilcoxon

rows = list(csv.DictReader(open("splits.csv")))
train = [r["file"] for r in rows if r["split"] == "train"]
val = [r["file"] for r in rows if r["split"] == "val"]
patient = {r["file"]: r["patient"] for r in rows}
files = {n: prepare(n) for n in train + val}
COLS = SETS["all"]
THRS = [0.5, 0.6, 0.7, 0.8, 0.9]

def train_xgb(names):
    rng = np.random.default_rng(42)
    X, y = [], []
    for n in names:
        _, _, mask, _ = masks(n)
        box = ndi.find_objects(mask.astype(np.uint8))[0]
        d = np.load(files[n])
        lab = load_mask(n).astype(bool)[box].ravel()[d["idx"]]
        for cls, k in ((True, 1000), (False, 2000)):
            i = np.flatnonzero(lab == cls)
            i = rng.choice(i, min(k, len(i)), replace=False)
            X.append(d["X"][i][:, COLS].astype(np.float32))
            y.append(lab[i])
    model = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                          subsample=0.8, min_child_weight=50, random_state=42, n_jobs=-1)
    model.fit(np.concatenate(X), np.concatenate(y).astype(int))
    return model

def dice_per_threshold(model, n, thrs):
    _, _, mask, zooms = masks(n)
    gt = load_mask(n).astype(bool)
    d = np.load(files[n])
    p = np.zeros(tuple(d["shape"]), dtype=np.float32)
    p.ravel()[d["idx"]] = model.predict_proba(d["X"][:, COLS].astype(np.float32))[:, 1]
    box = ndi.find_objects(mask.astype(np.uint8))[0]
    top = np.flatnonzero(mask.any(axis=(0, 1))).max()
    ok = (top - np.arange(mask.shape[2])) * float(zooms[2]) <= 150
    out = {}
    for t in thrs:
        lab, _ = ndi.label(p >= t)
        keep = np.bincount(lab.ravel()) * float(d["vox"]) >= 0.5
        keep[0] = False
        pred = np.zeros(gt.shape, dtype=bool)
        pred[box] = keep[lab]
        pred &= ok[None, None, :]
        out[t] = 2 * (pred & gt).sum() / max(pred.sum() + gt.sum(), 1)
    return out

pats = np.array(sorted({patient[n] for n in train}))
folds = np.array_split(np.random.default_rng(42).permutation(pats), 5)
cv = {}
for k, fold in enumerate(folds):
    model = train_xgb([n for n in train if patient[n] not in fold])
    for n in [n for n in train if patient[n] in fold]:
        cv[n] = dice_per_threshold(model, n, THRS)
    print("fold", k + 1, "done", flush=True)

means = {t: np.mean([cv[n][t] for n in train]) for t in THRS}
for t in THRS:
    print(f"threshold {t}: train CV Dice {means[t]:.4f}")
best = max(means, key=means.get)

model = train_xgb(train)
v = [dice_per_threshold(model, n, [best])[best] for n in val]
print(f"BEST threshold {best} | CV Dice {means[best]:.4f} (RF 0.3824) | val Dice {np.mean(v):.4f} (RF 0.391)")