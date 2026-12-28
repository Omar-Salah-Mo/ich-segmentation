# Research log

## 2026-12-24 — Skull stripping (train set only, 116 scans)

| Version | Method | Bleed kept (all voxels) | Scans < 90% | Median volume |
|---|---|---|---|---|
| v1 | largest 3D soft-tissue component | 99.7% | not recorded | not recorded |
| v2 | per-slice skull convex hull | 98.2% | 5 | 1513 ml |
| v3 | v2 + head outline minus 6 mm where bone is missing | 99.4% | 1 | 1543 ml |

- v1 rejected: mask included scalp and eyes.
- Decision: use v3 (09_skull_v3.py). MARGIN_MM = 6 is an assumption, MIN_GAP_DEG = 15.
- v3 only adds voxels to v2, so bleed kept cannot decrease. Added volume: median 1.1 ml, max 290 ml.

### Limitations
- v3 includes extracranial fluid and parts of the skin flap in craniectomy cases.
- Small regions outside the skull remain in some slices (inherited from v2).
- Some annotated bleed lies outside the skull (ID_f4795940).
- Visual check covered only the 6 worst and 6 largest-addition scans (one slice each).
## 2026-12-24: Skull stripping validation (val, 38 scans)
Rules fixed before the run: parameters frozen; pass if overall bleed retention >= 99% and no scan < 95%.

| Method | Overall | Mean | Median | Min | Scans < 95% |
|---|---|---|---|---|---|
| v2 | 99.58% | 99.61% | 99.99% | 90.23% | 1 |
| v3 | 99.85% | 99.87% | 100.00% | 98.69% | 0 |

- v3 passed. It improved only 1 of 38 patients (craniectomy, 90.2% -> 100%), none got worse. Wilcoxon p = 0.32, not meaningful with one non-zero difference.
- Only 2 confirmed craniectomy scans in val: report case by case.
- Craniectomy labels: AI-assisted visual review (Claude), 3 slices per scan, not verified by a radiologist.
- Not done: BET-CT comparison, mask Dice/precision, leakage score. No claim of superiority or of mask accuracy.
- Test set untouched.

## 2026-12-24: Random Forest ablation (train, 116 scans, 5-fold patient-level CV)
| Method | Mean Dice | Median Dice | Sensitivity | Precision |
|---|---|---|---|---|
| threshold (selected per fold) | 0.2409 | 0.1876 | - | - |
| RF hu | 0.1868 | 0.1294 | 0.261 | 0.210 |
| RF hu+local | 0.2585 | 0.2270 | 0.297 | 0.299 |
| RF +dist | 0.3251 | 0.3231 | 0.336 | 0.394 |
| RF +sym | 0.3222 | 0.3045 | 0.303 | 0.414 |
| RF all | 0.3757 | 0.3878 | 0.386 | 0.440 |

- all vs threshold: +0.135 per patient (Wilcoxon p = 6e-16).
- Per-label sensitivity (all): EDH 0.395, IPH 0.524, IVH 0.306, SAH 0.212, SDH 0.230; hypodense SDH 0.008 (n=7).
- EDH and SDH did not improve over hu only (0.520, 0.271).
- Limits: features were chosen after looking at train data; patient ID from file names unconfirmed; label mapping checked visually only.
- Val and test not used.
## Error review (train, 18_errors.py)
- Reviewed 6 worst large-bleed scans and 3 hypodense SDH scans (one slice each, no radiologist).
- Failures seen: hypodense collections, thin collections next to bone, post-operative scans, false positives on the midline and possibly on the scalp.
- 18_errors.py now uses the same scan order as 17_rf.py; all 9 Dice values match the CSV.

## Val rules (written before running RF on val)
- Model: "all" features, same RF settings as 17_rf.py, trained once on all train scans (splits.csv order), seed 42.
- Threshold and min size: median of the values chosen in the 5 train folds for "all".
- Baseline: HU threshold chosen on all train scans.
- Primary metric: mean Dice per scan. Secondary: median Dice, sensitivity, precision, sensitivity per label.
- Comparison: paired Wilcoxon, RF vs baseline, one value per patient.
- Run once. No changes to the model after seeing val.
- Note: val was already used once to check skull stripping (skull.py v3).

## Val result, RF "all" (19_rf_val.py, run once)
- 38 scans, 38 patients, t=0.8, min_ml=0.5
- HU threshold baseline: Dice mean 0.2713, median 0.2427
- RF all: Dice mean 0.3894, median 0.3394, sens 0.392, prec 0.450
- RF - baseline per patient: +0.1180, Wilcoxon p = 1.8e-05
- Sensitivity per label: EDH 0.044 (n=3), IPH 0.562 (n=26), IVH 0.286 (n=19), SAH 0.120 (n=17), SDH 0.253 (n=12)
- Hypodense SDH: sens 0.000 (n=1)
- Model not changed after seeing val. Test not used.

## Earlier train-only results (logged late, copied from handoff v5)
### Filters (threshold method), mean Dice
- none 0.1351, median3 0.1365, median5 0.1366, gauss1 0.1375. No meaningful effect.
### Post-processing
- Best: gauss1, t=49 HU, erosion 6 px, min 0.5 ml: Dice mean 0.2448, median 0.1936, sens 0.287, prec 0.270.
- Without post-processing: mean Dice 0.1376. Erosion 6 is at the grid edge; not frozen.
### Bleed loss (mean over scans)
- below threshold 54.9%, erosion 11.1%, min size 4.7%, outside skull mask 0.4%, above 100 HU 0.2%, found 28.6%.
### Dice by bleed size
- <10 ml 0.087 (n=44), 10-30 ml 0.268 (n=31), >30 ml 0.397 (n=41).
### Labels (median HU / % below 49 HU)
- 1: 57/25.8, 2: 53/39.8, 3: 47/53.9, 4: 45/62.0, 5: 46/54.0.
- Visual mapping: 1=EDH, 2=IPH, 3=IVH, 4=SAH, 5=SDH. Not officially confirmed.

## Label mapping confirmed
- Source: https://huggingface.co/datasets/Wendy-Fly/BHSD/resolve/main/dataset.json
- 0 background, 1 epidural, 2 intraparenchymal, 3 intraventricular, 4 subarachnoid, 5 subdural. Matches the earlier visual mapping.
- Open: dataset.json says licence "AIML", dataset card says MIT. Check this and the RSNA terms before publishing.

## Patient split check (splits.csv)
- 192 scans, 191 unique first IDs, 192 unique second IDs. No first ID shared between train, val and test.
- Assumption: first ID = RSNA PatientID, second ID = StudyInstanceUID (matches ID format; not confirmed by the BHSD authors).

## Slice-level detection, train CV (22_slice_detect.py)
- Rule: a slice is positive if the RF predicts any voxel in it (same forests, t and min size as 17_rf.py).
- Slices: 1435 with bleed, 2448 without (all from patients with bleed).
- TP 1132, FN 303, FP 848, TN 1600. Sensitivity 0.789, specificity 0.654.

## Rule for slice-level area threshold (written before running 23_area_threshold.py)
- Slice positive if predicted area in the slice >= A mm2 (and > 0).
- A from {0, 10, 25, 50, 100, 200, 400}, chosen per fold on the inner patient split (same as 17_rf.py): highest specificity with sensitivity >= 0.75; otherwise A = 0.
- Train only. Designed after seeing the baseline detection result (sens 0.789, spec 0.654).

## Result of 23_area_threshold.py
- Chosen A per fold: 25, 25, 10, 10, 0 mm2.
- TP 1059, FN 376, FP 735, TN 1713. Sensitivity 0.738, specificity 0.700.
- Sensitivity fell below the 0.75 target on test folds. Threshold not adopted; baseline (A=0) kept.

## Program-chosen key slice, train CV (24_best_slice.py)
- Slice with the largest predicted area per scan; ground truth used only for scoring.
- Chosen slice contains bleed: 75/116 (0.647). Random slice: 0.366. No prediction: 6 scans.
- True bleed area in chosen slice / largest: median 0.77 (scans with no prediction count as 0).

## Rule for removing non-brain slices (written before running 26_slice_fill.py)
- Error review: several false positives are in face/neck slices below the brain.
- Drop a slice if mask area / convex hull area of bone < F. F from {0.3, 0.4, 0.5, 0.6, 0.7, 0.8}, train only.
- Take the highest F that keeps >= 99% of the bleed voxels now inside the mask, with no scan below 95%. Otherwise reject.
- Designed after seeing val results.

## Result of 26_slice_fill.py: rejected
- F=0.3: bleed kept 99.72%, worst scan 74.8% (below 95%), clean slices removed 332/2115. Higher F was worse.

## Rule for 27_bottom_fill.py (written before running)
- Same F values and criteria (>= 99% overall, no scan < 95%), but only slices BELOW the lowest slice with fill >= F are dropped.
- Designed after seeing the result of 26 (train only).

## Result of 27_bottom_fill.py
- Only F=0.3 met the criteria (100% kept), removing just 12/2115 clean slices. Not useful.

## Rule for 28_top_distance.py (written before running)
- Drop slices more than D mm below the highest slice with mask. D from {100..180 step 10}, train only.
- Take the smallest D that keeps >= 99% of the bleed voxels inside the mask, no scan below 95%.

## Result of 28_top_distance.py
- Smallest D meeting the criteria: 150 mm (99.99% bleed kept, worst scan 99.6%, 130/2115 clean slices removed). D=140 failed (worst 94.5%).
- D chosen on all train scans, so it may be slightly optimistic.

## Result of 29_effect.py (train CV, D = 150 mm)
- Before: sens 0.789, spec 0.654, mean Dice 0.3757, key slice 75/116.
- After: sens 0.787, spec 0.694, mean Dice 0.3799, key slice 76/116 (FP slices 848 -> 748, FN 303 -> 306).
- Rule proposed for the final pipeline. Designed on train after seeing val; val result not rerun.

## 2026-12-25 - Rule for extra val metrics (written before computing)
- Purpose: add HD95, and baseline precision/recall. No parameter changes, no D=150 rule (same setup as 19_rf_val.py).
- Predictions are regenerated; per-scan Dice must match val_rf_results.csv, otherwise stop and investigate.
- HD95: 3D, in mm (voxel spacing), 95th percentile of the pooled surface distances in both directions.
- Empty prediction: HD95 undefined. Report the number of such scans per method; compare methods on scans where both are defined.
- Test set not used.

## 2026-12-25 - Bug found: baseline Dice ignored bleed outside the brain-mask box
- Cause: baseline_dice() in 17_rf.py received gt cropped to the box. The RF used the full gt.
- Affected: 5 train/val scans (max 0.21% of a scan's bleed). ID_268b38fe: 16 voxels, Dice 0.36149 -> 0.36146.
- Fix: report baseline metrics on the full gt. No parameters changed.

## Val metrics (val_metrics.csv; same predictions as the single val run)
- base dice: 0.2713 +/- 0.2554, median 0.2427, n=38
- base iou: 0.1848 +/- 0.1949, median 0.1381, n=38
- base recall: 0.3193 +/- 0.2581, median 0.2513, n=38
- base precision: 0.2963 +/- 0.3059, median 0.2099, n=38
- base hd95: 84.5133 +/- 33.2742, median 80.2896, n=36
- rf dice: 0.3894 +/- 0.3270, median 0.3394, n=38
- rf iou: 0.2961 +/- 0.2778, median 0.2053, n=38
- rf recall: 0.3917 +/- 0.3223, median 0.3930, n=38
- rf precision: 0.4505 +/- 0.3820, median 0.5052, n=38
- rf hd95: 58.4837 +/- 38.4046, median 51.1588, n=35
- Baseline Dice against full ground truth: val mean unchanged; train best-vs-second margin 0.00188.

## Rule for 33_texture_rule.py (written before running)
- Per slice: fraction of mask pixels (eroded 3 px) with local std 5x5 > 8 HU. Drop the slice if fraction > G.
- G from {0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50}, train only. Take the smallest G keeping >= 99% of bleed inside the mask, no scan below 95%.
- Useful only if texture + D=150 removes more clean slices than D=150 alone (130) and still meets the criteria.

## Result of 33_texture_rule.py: rejected
- No G met the criteria. Best G=0.5: 99.81% bleed kept, worst scan 90.1% (below 95%); clean slices removed 105 alone, 207 with D=150.
- D=150 alone remains the only rule that met the criteria (130 slices).

## 2026-12-26 Experiment 34: mask propagation vs D=150 (train only)
Rule: a method passes if it keeps >=99% of bleed inside the v3 mask overall and no scan below 95%.
Among passing methods, pick the one removing more mask voxels from slices without bleed; if close, keep D=150.
Note: designed after seeing val results.
Result 34: propagation fails (worst scan 91.3% at F=0.3/0.5/0.7), so any combination with it also fails. D150 passes (99.99%, worst 99.6%).
FROZEN before test: RF all features, t=0.8, min 0.5 ml, then D=150. Same D=150 applied to the baseline. Test results reported with and without D=150.
Result 34: propagation fails (worst scan 91.3% at F=0.3/0.5/0.7), so any combination with it also fails. D150 passes (99.99%, worst 99.6%).
FROZEN before test: RF all features, t=0.8, min 0.5 ml, then D=150. Same D=150 applied to the baseline. Test results reported with and without D=150.
TEST run once on 2026-12-26 (35_test.py). RF+D150 Dice 0.324, baseline+D150 0.232, p=6.34e-06. No changes after this.
Exp 38 (after test, train CV only): RF all vs RF all + LoG (sigma 1,3). Useful only if mean Dice gain >= 0.01 and p < 0.05. Test is not rerun.
