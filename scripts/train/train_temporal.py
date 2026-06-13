#!/usr/bin/env python3
"""
Temporal training pipeline (replaces random KFold for tuning/evaluation).

Validation: day-48 + early day-49 night -> predict held-out day-49 night slots
(same structure as validate.py and the real test task).

Features (src/temporal_features.py):
  - cyclical time (sin/cos hour & slot)
  - intraday lags lag_1/2/3, rolling mean/std (15-min steps)
  - cross-day same-slot demand (d48_same_slot)
  - day-49 last known demand per geohash (persistence anchor)
  - target encodings for XGB (fit on train fold only during CV)

Models:
  1. CatBoost — native categoricals  -> submission_catboost.csv
  2. XGBoost  — target-encoded nums  -> submission_full.csv
  3. Blend    — temporal-OOF weights -> submission_ensemble.csv

Usage (from project root):
  python scripts/train/train_temporal.py           # train + predict test
  python scripts/train/train_temporal.py --cv-only # temporal CV scores only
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
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
from scipy.optimize import minimize
from sklearn.metrics import r2_score

from src.temporal_features import (
    CAT_COLS,
    build_temporal_features,
    feature_matrix,
)

warnings.filterwarnings("ignore")

DAY49_WEIGHT = 40.0


def comp_score(y: np.ndarray, p: np.ndarray) -> float:
    return max(0.0, 100.0 * r2_score(y, p))


def temporal_folds(day49: pd.DataFrame) -> list[list[str]]:
    night_ts = sorted(day49["timestamp"].unique())
    return [night_ts[i::3] for i in range(3)]


def day49_weights(days: np.ndarray, w49: float = DAY49_WEIGHT) -> np.ndarray:
    return np.where(days == day49_value(days), w49, 1.0)


def day49_value(days: np.ndarray) -> float:
    return float(np.max(days))


def make_catboost() -> CatBoostRegressor:
    return CatBoostRegressor(
        iterations=2000,
        learning_rate=0.04,
        depth=8,
        l2_leaf_reg=3,
        loss_function="RMSE",
        eval_metric="R2",
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        early_stopping_rounds=100,
    )


def make_xgb(*, for_eval: bool = True) -> xgb.XGBRegressor:
    kw = dict(
        n_estimators=2000 if for_eval else 1500,
        learning_rate=0.03,
        max_depth=7,
        min_child_weight=15,
        subsample=0.85,
        colsample_bytree=0.8,
        reg_alpha=0.3,
        reg_lambda=2.0,
        tree_method="hist",
        random_state=42,
        verbosity=0,
    )
    if for_eval:
        kw["early_stopping_rounds"] = 80
    return xgb.XGBRegressor(**kw)


def fit_predict_catboost(
    tr: pd.DataFrame,
    va: pd.DataFrame | None,
    te: pd.DataFrame | None,
    feats: list[str],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    cat_idx = [feats.index(c) for c in CAT_COLS if c in feats]
    X = feature_matrix(tr, feats)
    y = tr["demand"].values
    w = day49_weights(tr["day"].values)

    model = make_catboost()
    if va is not None and len(va):
        Xv = feature_matrix(va, feats)
        yv = va["demand"].values
        model.fit(
            Pool(X, y, weight=w, cat_features=cat_idx),
            eval_set=Pool(Xv, yv, cat_features=cat_idx),
        )
        va_pred = np.clip(model.predict(Xv), 0, 1)
    else:
        model.fit(Pool(X, y, weight=w, cat_features=cat_idx))
        va_pred = None

    te_pred = None
    if te is not None:
        Xt = feature_matrix(te, feats)
        te_pred = np.clip(model.predict(Pool(Xt, cat_features=cat_idx)), 0, 1)
    return va_pred, te_pred


def fit_predict_xgb(
    tr: pd.DataFrame,
    va: pd.DataFrame | None,
    te: pd.DataFrame | None,
    feats: list[str],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    X = feature_matrix(tr, feats, for_xgb=True)
    y = tr["demand"].values
    w = day49_weights(tr["day"].values)

    model = make_xgb(for_eval=va is not None and len(va) > 0)
    if va is not None and len(va):
        Xv = feature_matrix(va, feats, for_xgb=True)
        yv = va["demand"].values
        model.fit(X, y, sample_weight=w, eval_set=[(Xv, yv)], verbose=False)
        va_pred = np.clip(model.predict(Xv), 0, 1)
    else:
        model.fit(X, y, sample_weight=w, verbose=False)
        va_pred = None

    te_pred = None
    if te is not None:
        Xt = feature_matrix(te, feats, for_xgb=True)
        te_pred = np.clip(model.predict(Xt), 0, 1)
    return va_pred, te_pred


def run_temporal_cv(train: pd.DataFrame) -> dict[str, float]:
    day48 = train[train["day"] == train["day"].min()].copy()
    day49 = train[train["day"] == train["day"].max()].copy()

    cb_oof, xgb_oof = [], []
    all_y = []

    print("\nTemporal CV (day48 + partial day49 -> held-out night slots)\n")
    for fold_i, val_ts in enumerate(temporal_folds(day49), 1):
        seen49 = day49[~day49["timestamp"].isin(val_ts)]
        val49 = day49[day49["timestamp"].isin(val_ts)]
        train_part = pd.concat([day48, seen49], ignore_index=True)

        tr_fe, va_fe, feats, _ = build_temporal_features(
            train_part,
            val49,
            history=train_part,
            te_source=train_part,
            fit_te=True,
        )

        cb_p, _ = fit_predict_catboost(tr_fe, va_fe, None, feats)
        xg_p, _ = fit_predict_xgb(tr_fe, va_fe, None, feats)
        y = va_fe["demand"].values

        cb_r2 = r2_score(y, cb_p)
        xg_r2 = r2_score(y, xg_p)
        print(f"  fold {fold_i}  val slots={val_ts}")
        print(f"    CatBoost R²={cb_r2:.4f}  score={comp_score(y, cb_p):.2f}")
        print(f"    XGBoost  R²={xg_r2:.4f}  score={comp_score(y, xg_p):.2f}")

        cb_oof.append(cb_p)
        xgb_oof.append(xg_p)
        all_y.append(y)

    y = np.concatenate(all_y)
    cb_all = np.concatenate(cb_oof)
    xg_all = np.concatenate(xgb_oof)

    cb_r2 = r2_score(y, cb_all)
    xg_r2 = r2_score(y, xg_all)

    def neg_r2(w):
        w = np.array(w)
        w = w / w.sum()
        blend = w[0] * cb_all + w[1] * xg_all
        return -r2_score(y, blend)

    res = minimize(neg_r2, [0.5, 0.5], bounds=[(0, 1), (0, 1)],
                   constraints={"type": "eq", "fun": lambda w: sum(w) - 1})
    bw = res.x / res.x.sum()
    blend = bw[0] * cb_all + bw[1] * xg_all
    bl_r2 = r2_score(y, blend)

    print(f"\n  Overall CatBoost  R²={cb_r2:.4f}  score={comp_score(y, cb_all):.2f}")
    print(f"  Overall XGBoost   R²={xg_r2:.4f}  score={comp_score(y, xg_all):.2f}")
    print(f"  Temporal-OOF blend weights: CatBoost={bw[0]:.2f}  XGB={bw[1]:.2f}")
    print(f"  Blend R²={bl_r2:.4f}  score={comp_score(y, blend):.2f}\n")

    return {"catboost": cb_r2, "xgb": xg_r2, "blend": bl_r2, "w_cat": bw[0], "w_xgb": bw[1]}


def train_and_submit(train: pd.DataFrame, test: pd.DataFrame, blend_weights: tuple[float, float]) -> None:
    tr_fe, te_fe, feats, _ = build_temporal_features(
        train,
        test,
        history=train,
        te_source=train,
        fit_te=True,
    )

    print(f"Features: {len(feats)}  train={len(tr_fe):,}  test={len(te_fe):,}\n")

    print("Training CatBoost (full data) …")
    _, cb_test = fit_predict_catboost(tr_fe, None, te_fe, feats)

    print("Training XGBoost (full data) …")
    _, xg_test = fit_predict_xgb(tr_fe, None, te_fe, feats)

    w_cat, w_xgb = blend_weights
    ensemble = np.clip(w_cat * cb_test + w_xgb * xg_test, 0, 1)

    for name, pred in [
        ("submission_catboost.csv", cb_test),
        ("submission_full.csv", xg_test),
        ("submission_ensemble.csv", ensemble),
    ]:
        out = SUBMISSIONS_DIR / name
        pd.DataFrame({"Index": test["Index"], "demand": pred}).to_csv(out, index=False)
        print(f"  ✓ {name}  mean={pred.mean():.4f}")

    print(f"\nEnsemble weights: CatBoost={w_cat:.2f}  XGB={w_xgb:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv-only", action="store_true", help="run temporal CV only")
    ap.add_argument("--w-cat", type=float, default=None, help="override CatBoost blend weight")
    ap.add_argument("--w-xgb", type=float, default=None, help="override XGB blend weight")
    args = ap.parse_args()

    print("Loading data …")
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    cv = run_temporal_cv(train)

    if args.cv_only:
        return

    if args.w_cat is not None and args.w_xgb is not None:
        w = (args.w_cat, args.w_xgb)
    else:
        w = (cv["w_cat"], cv["w_xgb"])

    train_and_submit(train, test, w)


if __name__ == "__main__":
    main()
