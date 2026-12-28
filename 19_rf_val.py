import csv
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

OUT = "val_rf_results.csv"
if Path(OUT).exists():
    raise SystemExit("Val already run: " + OUT + " exists")

# load the functions of 17_rf.py without running the experiment again
exec(Path("17_rf.py").read_text().split('with open("splits.csv") as f:')[0])
assert not QUICK

with open("splits.csv") as f:
    rows = list(csv.DictReader(f))
train = [r["file"] for r in rows if r["split"] == "train"]
val = [r["file"] for r in rows if r["split"] == "val"]
patient = {r["file"]: r["patient"] for r in rows}
assert not {patient[n] for n in train} & {patient[n] for n in val}

# threshold and min size: median of the 5 train folds
with open("rf_scan_results.csv") as f:
    cv = {r["fold"]: r for r in csv.DictReader(f) if r["method"] == "all"}
assert len(cv) == 5
t = float(np.median([float(r["t"]) for r in cv.values()]))
v = float(np.median([float(r["min_ml"]) for r in cv.values()]))

files = {}
for i, n in enumerate(train + val, 1):
    files[n] = prepare(n)
    print(f"features {i}/{len(train + val)}", flush=True)

base_i = int(np.mean([np.load(files[n])["base"] for n in train], axis=0).argmax())
rf = train_rf(train, SETS["all"])

res = []
for n in val:
    d = np.load(files[n])
    dice, sens, prec, per = scan_eval(rf, n, SETS["all"], [(t, v)])[(t, v)]
    res.append(dict(file=n, patient=patient[n], base_dice=float(d["base"][base_i]),
                    dice=float(dice), sens=float(sens), prec=float(prec), hypo=int(d["hypo"]),
                    **{f"sens_l{c}": float(per[c - 1]) for c in range(1, 6)}))

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(res[0]))
    w.writeheader()
    w.writerows(res)

def col(k, items=res):
    return np.array([r[k] for r in items], dtype=float)

pats = sorted({r["patient"] for r in res})
diff = [np.mean([r["dice"] - r["base_dice"] for r in res if r["patient"] == p]) for p in pats]

print(f"\nVal scans: {len(res)} | patients: {len(pats)} | t={t} min_ml={v}")
print(f"Baseline Dice mean {col('base_dice').mean():.4f} median {np.median(col('base_dice')):.4f}")
print(f"RF all   Dice mean {col('dice').mean():.4f} median {np.median(col('dice')):.4f}")
print(f"RF sens {col('sens').mean():.3f} prec {col('prec').mean():.3f}")
print(f"RF - baseline per patient: {np.mean(diff):+.4f} | Wilcoxon p = {wilcoxon(diff).pvalue:.3g}")
for c, name in enumerate(["EDH", "IPH", "IVH", "SAH", "SDH"], 1):
    x = col(f"sens_l{c}")
    print(f"{name}: sens {np.nanmean(x):.3f} (n={np.sum(~np.isnan(x))})")
hyp = [r for r in res if r["hypo"] == 1]
if hyp:
    print(f"hypodense SDH: SDH sens {col('sens_l5', hyp).mean():.3f} (n={len(hyp)})")
