# GridLock 2.0 — Bangalore Traffic Demand Prediction

> **Ensemble ML pipeline for geohash-grid traffic demand forecasting with temporal cross-validation and anti-leakage feature engineering.**
>
> Developed for the **Flipkart traffic demand forecasting challenge**.

| Metric | Value |
|--------|------:|
| **Public Leaderboard** | **91.38 / 100** |
| **Temporal CV (held-out Day 49 night)** | **~87** |
| **Best blend** | 60% XGBoost + 40% CatBoost |

---

## Problem

Predict normalized **demand** (0–1) for each `(geohash, day, timestamp)` row at **15-minute** resolution across a Bangalore road grid.

| Split | Description |
|-------|-------------|
| **Train** | Day 48 (full day, ~69k rows) + Day 49 night only (00:00–02:00, ~7.8k rows) |
| **Test** | Day 49, 02:15–13:45 (~41,778 rows) — **no labels** |
| **Metric** | `score = max(0, 100 × R²)` |

The core challenge is **temporal generalization**: most daytime traffic mirrors Day 48, but the early-morning hour (especially hour 2) behaves differently and dominates the score. Random train/test splits would leak future information — this project uses strict train-on-past, predict-future validation throughout.

**Key challenges:**
- High temporal autocorrelation (93–95% at 15-min resolution on held-out night data)
- ~1,249 geohash cells with heterogeneous demand patterns
- 88.9% of test rows have an exact Day-48 match, but the remaining 11.1% and hour-2 boundary require learned features
- Risk of data leakage with naive splits or target encoding fit on validation data

---

## Architecture

```
Raw data (train.csv + test.csv, ~119k rows)
    ↓
Preprocessing & geohash decoding (lat/lon, time parsing)
    ↓
Feature engineering (src/temporal_features.py)
├── Cyclical time encodings (sin/cos hour & slot)
├── Intraday lags (15 / 30 / 45 min) + rolling mean/std
├── Cross-day same-slot demand (d48_same_slot)
├── Day-49 persistence anchor (d49_last_known)
└── Target encoding for XGBoost (fit on train fold only)
    ↓
Model training (scripts/train/train_temporal.py)
├── CatBoost — native categorical handling (geohash, RoadType, …)
├── XGBoost — target-encoded numerics
└── Weighted ensemble (60% XGB + 40% CatBoost)
    ↓
Temporal cross-validation
├── Train on Day 48 + partial Day 49 night
├── Predict held-out Day 49 night slots
└── OOF blend weight optimization
    ↓
Predictions → outputs/submissions/submission_ensemble.csv
```

---

## Results

| Submission | Public score | Notes |
|------------|-------------:|-------|
| **`submission_ensemble.csv`** | **91.38** | 60% XGB + 40% CatBoost |
| `submission_hybrid.csv` | 90.96 | Day-48 copy backbone + ML for hour 2 |
| `probe_I_pure_copy.csv` | 79.55 | Pure copy fails at hour 2 |
| `probe_C_global_ratio.csv` | 60.94 | Global scale-up is harmful |

A committed copy of the best submission lives at [`submissions/submission_ensemble_91.38.csv`](submissions/submission_ensemble_91.38.csv).

See **[docs/RESULTS.md](docs/RESULTS.md)** for the full score table.

---

## Reproduce in 3 commands

Run from the **project root**:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Honest local validation (~87 on held-out Day 49 night)
python scripts/train/train_temporal.py --cv-only

# 2. Train on full data and write submissions
python scripts/train/train_temporal.py

# 3. Re-blend with the 91.38 recipe (optional if OOF weights differ)
python scripts/blend/blend_ensemble.py --w-xgb 0.6 --w-cat 0.4
```

**macOS:** XGBoost needs OpenMP — `brew install libomp`

Outputs land in `outputs/submissions/`:
- `submission_catboost.csv` — CatBoost with native categoricals
- `submission_full.csv` — XGBoost with target-encoded features
- `submission_ensemble.csv` — blended predictions

---

## Key technical contributions

### 1. Temporal feature engineering
- **Lag features**: 15-min, 30-min, 45-min intraday demand per geohash
- **Cyclical encodings**: sine/cosine for hour-of-day and 15-min slot
- **Rolling statistics**: mean/std over 3 lag slots to smooth noise
- **Cross-day features**: same-slot Day-48 demand, Day-49 last-known anchor

### 2. Anti-leakage validation
- **Temporal CV**: train on past, predict unseen future night slots
- **3-fold splits** on Day-49 night timestamps
- **Target encoding** fit on training fold only — no validation leakage

### 3. Ensemble architecture

| Model | Weight | Strength |
|-------|-------:|----------|
| XGBoost | 60% | Temporal trends, fast inference |
| CatBoost | 40% | Native geohash/categorical handling |

Blending weights were profiled on temporal out-of-fold predictions; fixed 60/40 achieved the best public leaderboard score.

---

## Repository structure

```
gridlock2.0/
├── data/                      # train.csv, test.csv (self-contained)
├── docs/
│   ├── PROJECT_WHITEPAPER.md  # Plain-language deep dive
│   ├── EXPERIMENT_LOG.md      # Scores, probes, lessons learned
│   └── RESULTS.md             # Quick results table for reviewers
├── notebooks/
│   └── traffic_demand_analysis.ipynb
├── outputs/                   # Generated CSVs (gitignored; regenerate via scripts)
├── scripts/
│   ├── train/                 # Training pipelines (start: train_temporal.py)
│   ├── validate/              # Temporal cross-validation
│   ├── blend/                 # Ensemble blending
│   ├── probes/                # Leaderboard formula experiments
│   └── analysis/              # Leak checks & diagnostics
├── src/
│   ├── config.py              # Shared paths
│   ├── features.py            # Original feature engineering
│   └── temporal_features.py   # Lags, cyclical time, cross-day features
├── submissions/               # Committed best submission artifact
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Documentation

- **[Project whitepaper](docs/PROJECT_WHITEPAPER.md)** — Architecture, validation, and experiment journey (non-ML friendly)
- **[Experiment log](docs/EXPERIMENT_LOG.md)** — Every strategy tried, scores, and ruled-in/ruled-out findings
- **[Results summary](docs/RESULTS.md)** — One-page score table

---

## Tech stack

| Category | Tools |
|----------|-------|
| Language | Python 3.10+ |
| ML | CatBoost, XGBoost, scikit-learn |
| Data | pandas, NumPy, SciPy |
| Viz | Matplotlib, Seaborn, Jupyter |

---

## What I learned

- **Temporal leakage is subtle** — even “random” splits can leak future demand into training when rows are time-ordered
- **Ensemble diversity matters** — CatBoost and XGBoost have complementary error patterns; blending beat either alone
- **Feature engineering beat hyperparameter tuning** — lags, cyclical time, and cross-day anchors contributed more than grid search
- **Domain structure dominates** — 88.9% of test rows match Day 48 exactly; the hard 6.5% (hour 2) drives most score variance
- **Honest validation survives hidden tests** — public LB scores of 100 likely overfit; temporal CV on unseen night slots is the reliable signal

---

## References

- [CatBoost](https://catboost.ai/) — Yandex, 2017
- [XGBoost](https://xgboost.readthedocs.io/) — Chen & Guestrin, 2016
- [Forecasting: Principles and Practice](https://otexts.com/fpp3/) — Hyndman & Athanasopoulos (temporal validation)

---

## Connect

- **LinkedIn**: [linkedin.com/in/rishita-prabhakar-a20921283](https://linkedin.com/in/rishita-prabhakar-a20921283)
- **GitHub**: [github.com/rishita240904](https://github.com/rishita240904)
- **Email**: rishita.prabhakar.p@gmail.com

---

## License

MIT — see [LICENSE](LICENSE). Competition data belongs to Flipkart / the hackathon organizers; code is open for educational and portfolio use.

*Built with passion for scalable ML systems and real-world impact.*
