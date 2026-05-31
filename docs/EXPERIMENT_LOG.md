# Flipkart Traffic Demand — Experiment Log & Score Comparison

_Last updated: 2026-05-30_

A running record of every strategy tried, the script that produced it, the
prediction file, and the leaderboard score (where submitted). Use this to
compare approaches and decide what to submit next.

---

## 1. The problem in one picture

| What | Detail |
|------|--------|
| **Goal** | Predict `demand` (a continuous value in `[0, 1]`) per row |
| **Metric** | `score = max(0, 100 × R²)` — so 100 = perfect R² |
| **Train** | Day 48 = full day (~69k rows) + Day 49 = **night only** (00:00–02:00, 9 slots, ~7.8k rows) |
| **Test** | Day 49, hours **02:15–13:45** (41,778 rows) — timestamps with **no labels** |
| **Best so far** | **91.38** (`submission_ensemble.csv`) |
| **Public LB note** | Forum reports 100s = public-test overfitting; final = hidden test + code submit |

**The core difficulty:** we have *no* day-49 labels for daytime hours, so we
cannot locally validate the daytime rule. The only honest local signal is the
day-49 **night** slots (see `validate.py`).

---

## 2. Key facts established from the data (EDA)

| Finding | Value | Implication |
|---------|-------|-------------|
| Test rows with exact `(geohash, timestamp)` match in day 48 | **88.9%** | Day-48 lookup covers most rows |
| Rows with **no** exact match | 4,642 (**11.1%**) | Need a fallback rule |
| Hour-2 rows (02:15/02:30/02:45) | 2,698 (**6.5%**) | Hard night→morning boundary |
| Day-48 copy R² on held-out day-49 **night** | **0.49** | Copy is weak at night |
| Feature CatBoost R² on day-49 **night** | **0.76** | Features help at night (+0.27) |
| Day 48 vs Day 49 at same night slot | R²=0.49, corr=0.79 | Day 49 ≠ Day 48 (real change) |
| Median day49/day48 **night** ratio | **~1.6–1.7** | Night demand is ~1.6× higher |
| `Temperature` ↔ demand correlation | **0.003** | Temperature is basically noise |
| Demand quantization (×N integer?) | none | No count-based leak |
| `Index` / row-order leak | none | No trivial leak |
| Demand unique values | 76,507 / 77,299 | Continuous generated target |
| Feature importance (night model) | geo 38, **RoadType 31**, time 16 | Location + day-varying RoadType drive demand |

---

## 3. Submission log (scores)

> **Status legend:** ✅ submitted (score known) · ⏳ ready, not yet submitted · 🔬 internal/diagnostic

| # | File | Strategy (plain English) | Pred mean | Score | Status |
|---|------|--------------------------|-----------|-------|--------|
| **1** | **`submission_ensemble.csv`** | **CURRENT BEST.** 60% `submission_full.csv` (target-encoded XGBoost) + 40% `submission_catboost.csv` (native CatBoost) | — | **91.38** | ✅ |
| 2 | `submission_hybrid.csv` | Day-48 exact copy for hours 3–13; hour 2 = 75% ML + 25% scaled day-48; hierarchical fallback | 0.1104 | **90.96** | ✅ |
| 3 | `submission_best.csv` | Day-48 copy for h3–13; hour 2 = day-49 persistence (2:00 anchor) | 0.1071 | _not submitted_ | ⏳ |
| — | `submission_full.csv` | Target-encoded XGBoost (external script) | — | ~90.96 | 🔬 |
| — | `submission_catboost.csv` | Native categorical CatBoost (external script) | — | ~90.63 | 🔬 |
| — | `submission_histgb.csv` | HistGB + ordinal categoricals, `train_histgb.py` | — | _unknown_ | 🔬 |
| 4 | `probe_C_global_ratio.csv` | Day-48 copy × **1.638** applied to **all** hours | 0.1683 | **60.94** | ✅ |
| 5 | `probe_F_model_hard.csv` | Copy for daytime-exact; **night-calibrated** feature model for hour-2 + no-exact rows | 0.1076 | **80.09** | ✅ |
| 6 | `probe_I_pure_copy.csv` | **Pure day-48 copy everywhere** (incl. hour 2, no ratio, no ML), hierarchical fallback | 0.1059 | **79.55** | ✅ |
| 7 | `probe_H_calib_fallback.csv` | Copy backbone for all 37k exact rows; day-48-calibrated model for no-exact rows | 0.1064 | _pending_ | ⏳ |
| 8–12 | `probe_A/B/D/E/G` | Other formula/model probes | — | _pending_ | ⏳ |
| — | `submission.csv` | Raw 4-library ML ensemble (CatBoost+LGBM+XGB+HGBR), `train_final.py` | 0.1223 | ~90.x (earlier) | 🔬 |
| — | `submission_max.csv` | 92% ML + 8% formula channel, `train_max.py` | 0.1239 | earlier attempt | 🔬 |
| — | `submission_formula.csv` | Pure formula channel (d48 × ratio) | 0.1177 | earlier attempt | 🔬 |
| — | `submission_exact_catboost.csv` | CatBoost variant | 0.1169 | earlier attempt | 🔬 |
| — | `submission_residual_delta.csv` | Predict day-to-day delta with LightGBM, `train_residual_delta.py` | 0.1544 | earlier (inflated) | 🔬 |

_Note: the earlier `submission*.csv` files were the first ~12 attempts; their exact
individual scores weren't logged, but the best of that family reached **90.96**
via the hybrid. Fill in pending scores as you submit._

---

## 4. What we have LEARNED (ruled in / ruled out)

### ✅ Confirmed TRUE
- **Day-48 copy is the correct level for daytime (hours 3–13).** The 90.96
  backbone is built on this.
- **Feature modeling beats copy on the night segment** (0.49 → 0.76), where
  RoadType + geohash + time-of-day carry the signal.
- **The target has no trivial leak** (not quantized, no Index alignment, temp is noise).

### ❌ Confirmed FALSE / harmful
- **Scaling demand up hurts.** Probe C (×1.64 everywhere) → 60.94 (−30 pts).
- **Night-calibrated models inflate daytime and hurt.** Probe F → 80.09 (−11 pts).
  The day-49 night up-weighting dragged predictions ~1.6× too high.
- **General rule:** _any prediction pushed ABOVE the day-48 level loses points._

### 🔑 BREAKTHROUGH findings (after probe I = 79.55)
- **Hour 2 dominates the score.** Probe I changed *only* hour 2 vs hybrid
  (hours 3–13 identical) yet dropped 90.96 → **79.55** (−11.4 pts). R² is driven
  by high-demand rows, and 2 AM night demand is high/spiky.
- **Demand is ~0.95 autocorrelated at 15-min resolution.** Validated on held-out
  day-49 night: predicting a slot from the value 15 min earlier gives R² 0.93–0.95.
- **The day-49 data ends at 2:00; test hour-2 is 2:15/2:30/2:45** — 1–3 steps from a
  real day-49 anchor. Flat day-49 **persistence** beats day-48 copy massively here:

  | hour-2 method | R² (held-out night) |
  |---------------|---------------------|
  | day-48 copy | ~0.70 |
  | anchor × day-48 shape | ~0.02 (day-48 shape is noise) |
  | **flat day-49 persistence** | **0.89–0.95** |

- 91.5% of hour-2 test cells have a day-49 2:00 anchor (98.1% have some night value).
- **Determinism ceiling:** in-sample day-48 fit = 0.975 but day-49 transfer = 0.74 →
  a real day effect the features can't explain. No leak in temp/Index/sample/quantization.
  Geohashes decode to the Indian Ocean → fully **synthetic** data.

### 📢 Forum insight (public vs final evaluation)
- Participants report **two test sets**: public (`test.csv`) vs **hidden** (final code run).
- **100 on public LB ≈ overfitting public labels**, not a generalizable solution.
- **Final ranking** likely uses hidden data + submitted Python — honest ~91 models may
  beat public 100s when re-evaluated.

### ❓ Still open (honest gains, not public LB gaming)
1. Blend **ensemble (91.38)** with **hour-2 day-49 persistence** (validated R² 0.89–0.95).
2. Tune ensemble weights (0.6/0.4) or add a third diverse model.
3. Prepare one **clean end-to-end script** for final submission (no hardcoded row counts).

---

## 5. Decision guide for the next submissions

Submit in this order (cheapest information first):

1. **`probe_I_pure_copy.csv`**
   - If **> 90.96** → hour-2 ML blend was inflating; lock pure copy.
   - If **< 90.96** → hybrid's hour-2 blend genuinely helps; keep it.

2. **`probe_H_calib_fallback.csv`**
   - If **> probe I** → calibrated model helps on the 11%; push it harder
     (more features, ensemble) on no-exact rows only.
   - If **< probe I** → rare cells are near their ceiling; the gap is in the
     daytime-exact backbone (see open question 3).

---

## 6. Scripts that produce each file

| Script | Produces | Purpose |
|--------|----------|---------|
| `train_final.py` | `submission.csv` | 4-library ML ensemble (CatBoost+LGBM+XGB+HGBR) |
| `scripts/train/train_temporal.py` | `outputs/submissions/submission_*.csv` | Temporal CV + lags + CatBoost/XGB |
| `src/temporal_features.py` | (features) | Intraday lags, rolling stats, cyclical time, TE |
| `blend_ensemble.py` | `submission_ensemble.csv` | Blend with `--w-cat` / `--w-xgb` (default 0.4/0.6) |
| `build_best.py` | `submission_best.csv` | Copy daytime + day-49 persistence for hour 2 |
| `train_hybrid.py` | `submission_hybrid.csv` | Formula + hour-2 ML blend (90.96) |
| `train_max.py` / `blend_max.py` | `submission_max.csv` | 92% ML + 8% formula |
| `train_residual_delta.py` | `submission_residual_delta.csv` | day-to-day delta model |
| `formula_probe.py` | `probe_A … probe_E` + `probe_diff_report.csv` | 5 pure-formula rule variants + diff report |
| `probe_model_hybrid.py` | `probe_F`, `probe_G` | night-calibrated model on hard rows / everywhere |
| `probe_calibrated.py` | `probe_H`, `probe_I` | day-48-calibrated fallback / pure copy floor |
| `validate.py` | (no file) | Faithful CV on day-49 night slots |

---

## 7. Glossary (for quick reference)

- **R²** — how well predictions track the true values; 1.0 = perfect. Systematic
  bias (e.g. everything scaled up) destroys it, which is why probe C tanked.
- **geohash** — a short string encoding a lat/lon cell. First chars = coarse area.
- **Exact match** — a test row whose `(geohash, timestamp)` pair also exists in day 48.
- **Fallback chain** — when no exact match: back off to geo×hour → geo4×hour →
  geo mean → hour mean → global mean.
- **Calibration** — the overall *level* of predictions. Day-48 level is correct
  for daytime; night level (~1.6×) is too high.
