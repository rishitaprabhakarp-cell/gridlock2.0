# Flipkart Traffic Demand Prediction

Machine learning solution for the Flipkart traffic demand hackathon: predict normalized **demand** (0–1) for each `(geohash, day, timestamp)` row in the test set.

**Best public leaderboard score:** **91.38** (`outputs/submissions/submission_ensemble.csv` — 60% XGBoost + 40% CatBoost)

## Problem summary

| Split | Description |
|-------|-------------|
| **Train** | Day 48 (full day) + Day 49 night only (00:00–02:00) |
| **Test** | Day 49, 02:15–13:45 (~41,778 rows) |
| **Metric** | `score = max(0, 100 × R²)` between predicted and true demand |

The core challenge is **temporal generalization**: most daytime traffic looks like a copy of day 48, but the early-morning hour (especially hour 2) behaves differently and dominates the score.

## Project structure

```
flipkart-hack/
├── data/                      # train.csv, test.csv, sample_submission.csv
├── docs/
│   ├── PROJECT_WHITEPAPER.md  # Plain-language explanation (non-ML friendly)
│   └── EXPERIMENT_LOG.md      # Scores, probes, lessons learned
├── notebooks/
│   └── traffic_demand_analysis.ipynb
├── outputs/
│   ├── submissions/           # Generated submission CSVs (gitignored)
│   └── probes/                # Formula probe outputs (gitignored)
├── scripts/
│   ├── train/                 # Training pipelines
│   ├── validate/              # Temporal cross-validation
│   ├── blend/                 # Ensemble blending
│   ├── probes/                # Leaderboard formula experiments
│   └── analysis/              # Leak checks & diagnostics
├── src/
│   ├── config.py              # Shared paths (DATA_DIR, SUBMISSIONS_DIR, …)
│   ├── features.py            # Original feature engineering
│   └── temporal_features.py   # Lags, cyclical time, cross-day features
├── requirements.txt
└── README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**macOS:** XGBoost and LightGBM need OpenMP:

```bash
brew install libomp
```

## Quick start

Run all commands from the **project root**.

### Recommended pipeline (temporal features + CatBoost + XGBoost)

```bash
# Temporal cross-validation only (~87 score on held-out day-49 night)
python scripts/train/train_temporal.py --cv-only

# Train on full data and write submissions
python scripts/train/train_temporal.py
```

Outputs (in `outputs/submissions/`):

- `submission_catboost.csv` — CatBoost with native categoricals
- `submission_full.csv` — XGBoost with target-encoded features
- `submission_ensemble.csv` — OOF-weighted blend

### Re-blend with fixed weights (91.38 recipe)

```bash
python scripts/blend/blend_ensemble.py --w-xgb 0.6 --w-cat 0.4
```

### Other pipelines

```bash
# Faithful temporal validation (original feature set)
python scripts/validate/validate.py

# Legacy hybrid (90.96 public score)
python scripts/train/train_hybrid.py

# Formula probes for leaderboard experiments
python scripts/probes/formula_probe.py
```

## Documentation

- **[Project whitepaper](docs/PROJECT_WHITEPAPER.md)** — How the solution works, with diagrams; written for readers without an ML background.
- **[Experiment log](docs/EXPERIMENT_LOG.md)** — Submission scores, probe results, and what we learned.

## Key results

| Submission | Public score | Notes |
|------------|-------------|-------|
| `submission_ensemble.csv` | **91.38** | 0.6 × XGB + 0.4 × CatBoost |
| `submission_hybrid.csv` | 90.96 | Day-48 copy + ML for hour 2 |
| Probe C (global ratio) | 60.94 | Scaling day-48 up fails |
| Probe I (pure copy) | 79.55 | Hour 2 must not be pure copy |

## Notes for GitHub

- **Data** lives in `data/` and is included so the repo is self-contained.
- **Generated CSVs** under `outputs/` are gitignored; regenerate with the scripts above.
- **`.venv/`** and **`catboost_info/`** are gitignored.

## License

Hackathon/educational use. Competition data belongs to Flipkart / the hackathon organizers.
