# Results Summary

Quick reference for reviewers. Full experiment history: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

## Leaderboard

| Submission | Public score | Local temporal CV | Strategy |
|------------|-------------:|------------------:|----------|
| **`submission_ensemble.csv`** | **91.38** | ~87 (night holdout) | 60% XGBoost + 40% CatBoost |
| `submission_hybrid.csv` | 90.96 | — | Day-48 copy (h3–13) + ML for hour 2 |
| `probe_I_pure_copy.csv` | 79.55 | — | Pure day-48 copy (hour 2 fails) |
| `probe_C_global_ratio.csv` | 60.94 | — | Global scale-up (harmful) |

## Model comparison (temporal CV on held-out Day 49 night)

| Model | Typical R² | Notes |
|-------|-----------:|-------|
| Day-48 exact copy | ~0.49 | Weak at night boundary |
| CatBoost (features) | ~0.76 | Native categoricals |
| XGBoost (target-encoded) | ~0.87 | Strong on temporal patterns |
| Ensemble blend | ~0.87 | Best public LB after 60/40 weighting |

## Key validation numbers

| Finding | Value |
|---------|------:|
| Test rows with exact Day-48 `(geohash, timestamp)` match | 88.9% |
| Hour-2 rows (hard boundary) | 6.5% of test |
| 15-min demand autocorrelation (held-out night) | 0.93–0.95 |
| Flat Day-49 persistence R² at hour 2 | 0.89–0.95 |

## Metric

Competition score: `max(0, 100 × R²)` between predicted and true demand.
