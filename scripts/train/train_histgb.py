#!/usr/bin/env python3
"""
HistGradientBoosting with temporal features + optional temporal CV.

Uses src/temporal_features.py (lags, rolling stats, cyclical time) instead of
raw timestamp ordinals. For leaderboard submission use train_temporal.py;
this script is a lighter single-model baseline.

Run:
  python train_histgb.py
  python train_histgb.py --cv-only
"""

from __future__ import annotations


import sys
from pathlib import Path

_scripts_dir = Path(__file__).resolve().parents[1]
if str(_scripts_dir) not in sys.path:
    sys.path.insert(0, str(_scripts_dir))
from _bootstrap import setup
setup()

from src.config import DATA_DIR, SUBMISSIONS_DIR, PROBES_DIR

DATA = DATA_DIR

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.preprocessing import OrdinalEncoder

from src.temporal_features import CAT_COLS, build_temporal_features, feature_matrix

warnings.filterwarnings("ignore")
OUT = SUBMISSIONS_DIR / "submission_histgb.csv"


def temporal_cv(train: pd.DataFrame) -> float:
    day48 = train[train["day"] == train["day"].min()]
    day49 = train[train["day"] == train["day"].max()]
    night_ts = sorted(day49["timestamp"].unique())
    folds = [night_ts[i::3] for i in range(3)]
    all_y, all_p = [], []

    for val_ts in folds:
        train_part = pd.concat(
            [day48, day49[~day49["timestamp"].isin(val_ts)]], ignore_index=True
        )
        val_part = day49[day49["timestamp"].isin(val_ts)]
        tr_fe, va_fe, feats, _ = build_temporal_features(
            train_part, val_part, history=train_part, te_source=train_part, fit_te=True
        )
        X = feature_matrix(tr_fe, feats, for_xgb=True)
        y = tr_fe["demand"].values
        w = np.where(tr_fe["day"].values == train["day"].max(), 40.0, 1.0)
        Xv = feature_matrix(va_fe, feats, for_xgb=True)
        yv = va_fe["demand"].values

        model = HistGradientBoostingRegressor(
            max_iter=800, learning_rate=0.05, max_depth=8,
            l2_regularization=2.0, random_state=42,
        )
        model.fit(X, y, sample_weight=w)
        all_p.append(np.clip(model.predict(Xv), 0, 1))
        all_y.append(yv)

    y = np.concatenate(all_y)
    p = np.concatenate(all_p)
    return float(r2_score(y, p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv-only", action="store_true")
    args = ap.parse_args()

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    r2 = temporal_cv(train)
    print(f"Temporal CV R² (HistGB): {r2:.4f}  score={max(0, 100*r2):.2f}")
    if args.cv_only:
        return

    tr_fe, te_fe, feats, _ = build_temporal_features(
        train, test, history=train, te_source=train, fit_te=True
    )
    X = feature_matrix(tr_fe, feats, for_xgb=True)
    y = tr_fe["demand"].values
    w = np.where(tr_fe["day"].values == train["day"].max(), 40.0, 1.0)
    Xt = feature_matrix(te_fe, feats, for_xgb=True)

    model = HistGradientBoostingRegressor(
        max_iter=800, learning_rate=0.05, max_depth=8,
        l2_regularization=2.0, random_state=42,
    )
    model.fit(X, y, sample_weight=w)
    preds = np.clip(model.predict(Xt), 0, 1)
    pd.DataFrame({"Index": test["Index"], "demand": preds}).to_csv(OUT, index=False)
    print(f"✓ {OUT.name}  mean={preds.mean():.4f}")


if __name__ == "__main__":
    main()
