#!/usr/bin/env python3
"""
Faithful validation that mirrors the real test scenario:

  Test  = day-49 at timestamps NOT present in day-49 training rows.
  So we: train on  day48 (all) + day49 (subset of night slots)
         predict    day49 (held-out night slots, unseen during training)

This lets the model learn the day-48 -> day-49 level shift (from the day-49
slots it does see) and tests transfer to *unseen* day-49 slots -- exactly the
structure of the real leaderboard task. Target-encoding is built only on the
training portion, so there is no leakage.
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

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import r2_score

from src.features import build_feature_matrix

warnings.filterwarnings("ignore")


def comp_score(y, p):
    return max(0.0, 100.0 * r2_score(y, p))


def run_fold(train_part: pd.DataFrame, val_part: pd.DataFrame, day49_weight: float = 1.0) -> tuple[float, np.ndarray, np.ndarray, pd.Series]:
    tr_fe, va_fe, feats, _, _ = build_feature_matrix(train_part, val_part, fit=True)
    X, y = tr_fe[feats].reset_index(drop=True), tr_fe["demand"].values
    Xv, yv = va_fe[feats].reset_index(drop=True), va_fe["demand"].values
    cat_idx = [feats.index(c) for c in feats if c.endswith("_enc")]

    w = np.where(tr_fe["day"].values == 49, day49_weight, 1.0)

    model = CatBoostRegressor(
        iterations=1500, learning_rate=0.05, depth=8, l2_leaf_reg=3,
        loss_function="RMSE", eval_metric="R2",
        random_seed=42, verbose=False, early_stopping_rounds=120,
    )
    model.fit(Pool(X, y, weight=w, cat_features=cat_idx),
              eval_set=Pool(Xv, yv, cat_features=cat_idx))
    pred = np.clip(model.predict(Xv), 0, 1)
    imp = pd.Series(model.get_feature_importance(), index=feats)
    return r2_score(yv, pred), yv, pred, imp


def main() -> None:
    train = pd.read_csv(DATA / "train.csv")
    day48 = train[train["day"] == 48].copy()
    day49 = train[train["day"] == 49].copy()
    night_ts = sorted(day49["timestamp"].unique())
    print(f"day49 night slots: {night_ts}")

    # leave-one-slot-group-out across the 9 night slots
    rng = np.random.RandomState(0)
    folds = [night_ts[i::3] for i in range(3)]  # 3 groups of held-out slots

    for w49 in [40.0, 150.0]:
        all_y, all_p = [], []
        for val_ts in folds:
            seen49 = day49[~day49["timestamp"].isin(val_ts)]
            val49 = day49[day49["timestamp"].isin(val_ts)]
            train_part = pd.concat([day48, seen49], ignore_index=True)
            _, yv, pred, _ = run_fold(train_part, val49, day49_weight=w49)
            all_y.append(yv); all_p.append(pred)
        y = np.concatenate(all_y); p = np.concatenate(all_p)
        base = r2_score(y, p)
        # best global scale to correct residual day-level bias
        best_s = float(np.sum(y * p) / np.sum(p * p))
        best = r2_score(y, np.clip(p * best_s, 0, 1))
        print(f"day49_weight={w49:>6}:  CV R²={base:.4f}  "
              f"| +optimal scale×{best_s:.3f} -> R²={best:.4f}  "
              f"(pred μ={p.mean():.3f}, actual μ={y.mean():.3f})")


if __name__ == "__main__":
    main()
