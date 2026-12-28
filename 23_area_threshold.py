import csv
from pathlib import Path
exec(Path("17_rf.py").read_text().split('with open("splits.csv") as f:')[0])

res = {r["file"]: r for r in csv.DictReader(open("rf_scan_results.csv")) if r["method"] == "all"}
patient = {s["file"]: s["patient"] for s in csv.DictReader(open("splits.csv")) if s["split"] == "train"}
files = {n: prepare(n) for n in patient}
AREAS = [0, 10, 25, 50, 100, 200, 400]

def slices(rf, name, r):
    d = np.load(files[name])
    p = rf.predict_proba(d["X"][:, SETS["all"]].astype(np.float32))[:, 1]
    vol = np.zeros(tuple(d["shape"]), dtype=bool)
    vol.ravel()[d["idx"][p >= float(r["t"])]] = True
    lab, n = ndi.label(vol)
    keep = np.bincount(lab.ravel(), minlength=n + 1) * float(d["vox"]) >= float(r["min_ml"])
    keep[0] = False
    _, _, mask, zooms = masks(name)
    pred = np.zeros(mask.shape, dtype=bool)
    pred[ndi.find_objects(mask.astype(np.uint8))[0]] = keep[lab]
    return load_mask(name).any(axis=(0, 1)), pred.sum(axis=(0, 1)) * float(zooms[0] * zooms[1])

def counts(data, A):
    t = np.concatenate([x[0] for x in data])
    a = np.concatenate([x[1] for x in data])
    q = (a > 0) & (a >= A)
    return np.array([(t & q).sum(), (t & ~q).sum(), (~t & q).sum(), (~t & ~q).sum()])

def rates(c):
    return c[0] / (c[0] + c[1]), c[3] / (c[2] + c[3])

base = np.zeros(4, int)
new = np.zeros(4, int)
for k in range(1, 6):
    test = [n for n in patient if res[n]["fold"] == str(k)]
    train = [n for n in patient if n not in test]
    inner = np.random.default_rng(k).permutation(sorted({patient[n] for n in train}))
    held = set(inner[:max(1, len(inner) // 5)])
    in_val = [n for n in train if patient[n] in held]
    in_train = [n for n in train if patient[n] not in held]
    r = res[test[0]]

    rf = train_rf(in_train, SETS["all"])
    data = [slices(rf, n, r) for n in in_val]
    ok = [A for A in AREAS if rates(counts(data, A))[0] >= 0.75]
    A = max(ok, key=lambda a: (rates(counts(data, a))[1], -a)) if ok else 0

    rf = train_rf(train, SETS["all"])
    data = [slices(rf, n, r) for n in test]
    base += counts(data, 0)
    new += counts(data, A)
    print(f"fold {k}: A = {A} mm2", flush=True)

for name, c in (("A=0 (baseline)", base), ("chosen A", new)):
    s, p = rates(c)
    print(f"{name}: TP {c[0]} FN {c[1]} FP {c[2]} TN {c[3]} | sens {s:.3f} spec {p:.3f}")
