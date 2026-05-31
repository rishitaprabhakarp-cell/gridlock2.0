#!/usr/bin/env python3
"""
Traffic Demand Prediction — Final (All-Library Ensemble)
=========================================================
Libraries: XGBoost 3.2 + LightGBM 4.6 + CatBoost + HGBR
Feature set: proven v4 features only (no interaction noise)
Training: full-data only — validated that full > CV-average
Blend: scipy-optimised weights from 5-fold OOF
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

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import OrdinalEncoder

warnings.filterwarnings("ignore")

BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"
BASE32_MAP = {c: i for i, c in enumerate(BASE32)}


def decode_geohash(gh: str) -> tuple[float, float]:
    lat, lon = [-90.0, 90.0], [-180.0, 180.0]
    even = True
    for ch in str(gh):
        cd = BASE32_MAP.get(ch, 0)
        for mask in [16, 8, 4, 2, 1]:
            if even:
                mid = (lon[0] + lon[1]) / 2
                if cd & mask: lon[0] = mid
                else: lon[1] = mid
            else:
                mid = (lat[0] + lat[1]) / 2
                if cd & mask: lat[0] = mid
                else: lat[1] = mid
            even = not even
    return (lat[0] + lat[1]) / 2, (lon[0] + lon[1]) / 2


def parse_ts(t):
    try:
        h, m = map(int, str(t).split(":"))
        return h, m, h * 60 + m
    except Exception:
        return 0, 0, 0


def build_features(train: pd.DataFrame, test: pd.DataFrame):
    day48 = train[train["day"] == 48].copy()
    day49 = train[train["day"] == 49].copy()
    global_mean = train["demand"].mean()

    test_copy = test.copy()
    test_copy["demand"] = np.nan
    combined = pd.concat([train, test_copy], sort=False).reset_index(drop=True)
    n_tr = len(train)

    # ── Time ──────────────────────────────────
    tp = combined["timestamp"].apply(lambda x: pd.Series(parse_ts(x)))
    combined["hour"]         = tp[0].astype(int)
    combined["minute"]       = tp[1].astype(int)
    combined["time_minutes"] = tp[2].astype(int)
    combined["time_slot"]    = (combined["time_minutes"] / 15).astype(int)
    combined["hour_sin"]     = np.sin(2 * np.pi * combined["hour"] / 24)
    combined["hour_cos"]     = np.cos(2 * np.pi * combined["hour"] / 24)
    combined["slot_sin"]     = np.sin(2 * np.pi * combined["time_slot"] / 96)
    combined["slot_cos"]     = np.cos(2 * np.pi * combined["time_slot"] / 96)

    # ── Geohash spatial ───────────────────────
    coords = {g: decode_geohash(g) for g in combined["geohash"].unique()}
    combined["lat"]     = combined["geohash"].map(lambda g: coords[g][0])
    combined["lon"]     = combined["geohash"].map(lambda g: coords[g][1])
    combined["lat_lon"] = combined["lat"] * combined["lon"]
    for i in range(6):
        combined[f"gc{i}"] = combined["geohash"].str[i].map(BASE32_MAP).fillna(0).astype(int)
    combined["geo4"] = combined["geohash"].str[:4]
    combined["geo5"] = combined["geohash"].str[:5]

    # ── Road / weather ────────────────────────
    combined["is_highway"]  = (combined["RoadType"] == "Highway").astype(int)
    combined["is_street"]   = (combined["RoadType"] == "Street").astype(int)
    combined["NumberofLanes"] = pd.to_numeric(combined["NumberofLanes"], errors="coerce").fillna(1)
    combined["Temperature"]   = pd.to_numeric(combined["Temperature"], errors="coerce")
    combined["temp_missing"]    = combined["Temperature"].isna().astype(int)
    combined["weather_missing"] = combined["Weather"].isna().astype(int)
    combined["road_lanes"]      = combined["NumberofLanes"] * (
        combined["is_highway"] * 3 + combined["is_street"] * 2 + 1
    )
    combined["high_cap"] = (
        (combined["NumberofLanes"] >= 4) | (combined["is_highway"] == 1)
    ).astype(int)

    # ── Categorical encoding ──────────────────
    cat_cols = ["RoadType", "LargeVehicles", "Landmarks", "Weather"]
    for c in cat_cols:
        combined[c] = combined[c].astype(str)
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    enc.fit(combined[cat_cols])
    combined[cat_cols] = enc.transform(combined[cat_cols]).astype(int)

    # ── Day-48 lag features ───────────────────
    day48["hour"] = day48["timestamp"].apply(lambda x: parse_ts(x)[0])

    d48_exact = day48.groupby(["geohash", "timestamp"])["demand"].mean()
    combined["d48_exact_lag"] = combined.apply(
        lambda r: d48_exact.get((r["geohash"], r["timestamp"]), np.nan), axis=1
    )
    combined["lag_available"] = combined["d48_exact_lag"].notna().astype(int)

    d48_geo_mean   = day48.groupby("geohash")["demand"].mean()
    d48_geo_std    = day48.groupby("geohash")["demand"].std().fillna(0)
    d48_geo_median = day48.groupby("geohash")["demand"].median()
    d48_geo_max    = day48.groupby("geohash")["demand"].max()
    d48_geo_min    = day48.groupby("geohash")["demand"].min()
    combined["d48_geo_mean"]   = combined["geohash"].map(d48_geo_mean).fillna(global_mean)
    combined["d48_geo_std"]    = combined["geohash"].map(d48_geo_std).fillna(0)
    combined["d48_geo_median"] = combined["geohash"].map(d48_geo_median).fillna(global_mean)
    combined["d48_geo_max"]    = combined["geohash"].map(d48_geo_max).fillna(global_mean)
    combined["d48_geo_min"]    = combined["geohash"].map(d48_geo_min).fillna(global_mean)
    combined["d48_geo_range"]  = combined["d48_geo_max"] - combined["d48_geo_min"]

    d48_geo_hour  = day48.groupby(["geohash", "hour"])["demand"].mean()
    d48_hour_mean = day48.groupby("hour")["demand"].mean()
    combined["d48_geo_hour_mean"] = combined.apply(
        lambda r: d48_geo_hour.get((r["geohash"], r["hour"]), np.nan), axis=1
    )
    combined["d48_hour_mean"] = combined["hour"].map(d48_hour_mean).fillna(global_mean)

    # Hierarchical fallback: exact → geo_hour → geo_mean → hour_mean
    combined["d48_exact_lag"] = (
        combined["d48_exact_lag"]
        .fillna(combined["d48_geo_hour_mean"])
        .fillna(combined["d48_geo_mean"])
        .fillna(combined["d48_hour_mean"])
    )
    combined["d48_geo_hour_mean"] = (
        combined["d48_geo_hour_mean"].fillna(combined["d48_geo_mean"])
    )

    # ── Day-49 early features (direct test-day signal) ────────────────────
    d49_geo_mean = day49.groupby("geohash")["demand"].mean()
    d49_geo_std  = day49.groupby("geohash")["demand"].std().fillna(0)
    combined["d49_early_geo_mean"] = combined["geohash"].map(d49_geo_mean).fillna(
        combined["d48_geo_mean"]
    )
    combined["d49_early_geo_std"] = combined["geohash"].map(d49_geo_std).fillna(0)
    combined["demand_trend"] = (
        combined["d49_early_geo_mean"] / combined["d48_geo_mean"].clip(lower=1e-6)
    ).clip(0.2, 5.0)

    # ── Smoothed target encodings ─────────────
    def smooth_te(col, df, smoothing=30):
        s = df.groupby(col)["demand"].agg(["mean", "count"])
        return ((s["mean"] * s["count"] + global_mean * smoothing) / (s["count"] + smoothing)).to_dict()

    tr_tmp = train.copy()
    tr_tmp["hour"] = tr_tmp["timestamp"].apply(lambda x: parse_ts(x)[0])
    tr_tmp["geo4"] = tr_tmp["geohash"].str[:4]
    tr_tmp["geo5"] = tr_tmp["geohash"].str[:5]
    tr_tmp["geo_hour"] = tr_tmp["geohash"] + "_" + tr_tmp["hour"].astype(str)
    tr_tmp["rl_cat"]   = tr_tmp["RoadType"].astype(str) + "_" + tr_tmp["NumberofLanes"].astype(str)

    combined["geo_hour"] = combined["geohash"] + "_" + combined["hour"].astype(str)
    combined["rl_cat"]   = combined["RoadType"].astype(str) + "_" + combined["NumberofLanes"].astype(str)

    combined["geohash_te"]  = combined["geohash"].map(smooth_te("geohash", tr_tmp, 30)).fillna(global_mean)
    combined["geo4_te"]     = combined["geo4"].map(smooth_te("geo4", tr_tmp, 50)).fillna(global_mean)
    combined["geo5_te"]     = combined["geo5"].map(smooth_te("geo5", tr_tmp, 40)).fillna(global_mean)
    combined["geo_hour_te"] = combined["geo_hour"].map(smooth_te("geo_hour", tr_tmp, 10)).fillna(global_mean)
    combined["rl_te"]       = combined["rl_cat"].map(smooth_te("rl_cat", tr_tmp, 50)).fillna(global_mean)
    combined["geo_freq"]    = combined["geohash"].map(
        train["geohash"].value_counts().to_dict()
    ).fillna(0)

    combined["Temperature"] = combined["Temperature"].fillna(combined["Temperature"].median())

    drop = {"Index", "demand", "timestamp", "geohash", "geo4", "geo5", "geo_hour", "rl_cat"}
    feats = [c for c in combined.columns if c not in drop]
    return combined.iloc[:n_tr].copy(), combined.iloc[n_tr:].copy(), feats


def get_oof_and_full(X, y, X_test, cat_idx):
    """Run 5-fold OOF for blend weights; train full-data models for final predictions."""
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # ── Model specs ───────────────────────────
    cb_specs = [
        dict(iterations=2000, learning_rate=0.04, depth=7, l2_leaf_reg=3, random_seed=42, verbose=False),
        dict(iterations=2000, learning_rate=0.03, depth=8, l2_leaf_reg=2, random_seed=43, verbose=False),
        dict(iterations=2500, learning_rate=0.025, depth=7, l2_leaf_reg=4, random_seed=44, verbose=False),
    ]
    lgb_specs = [
        dict(n_estimators=3000, learning_rate=0.025, num_leaves=63, subsample=0.8,
             colsample_bytree=0.8, reg_alpha=0.3, reg_lambda=2.0, random_state=42, verbose=-1),
        dict(n_estimators=3000, learning_rate=0.02,  num_leaves=95, subsample=0.8,
             colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=3.0, random_state=43, verbose=-1),
    ]
    xgb_specs = [
        dict(n_estimators=3000, learning_rate=0.025, max_depth=6, min_child_weight=20,
             subsample=0.8, colsample_bytree=0.8, reg_alpha=0.3, reg_lambda=2.0,
             tree_method="hist", random_state=42, verbosity=0, early_stopping_rounds=50),
        dict(n_estimators=3000, learning_rate=0.02,  max_depth=7, min_child_weight=15,
             subsample=0.8, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=3.0,
             tree_method="hist", random_state=43, verbosity=0, early_stopping_rounds=50),
    ]
    hgb_specs = [
        dict(max_iter=2000, learning_rate=0.02, max_depth=6, min_samples_leaf=40,
             max_leaf_nodes=47, l2_regularization=3.0, random_state=42),
        dict(max_iter=2500, learning_rate=0.015, max_depth=7, min_samples_leaf=25,
             max_leaf_nodes=63, l2_regularization=1.5, random_state=43),
    ]

    n_cb, n_lgb, n_xgb, n_hgb = len(cb_specs), len(lgb_specs), len(xgb_specs), len(hgb_specs)
    n_total = n_cb + n_lgb + n_xgb + n_hgb

    oof  = [np.zeros(len(X)) for _ in range(n_total)]
    full = [np.zeros(len(X_test)) for _ in range(n_total)]

    # OOF
    for fold, (tr_idx, va_idx) in enumerate(kf.split(X), 1):
        print(f"  OOF fold {fold}/5 …")
        Xtr, Xva = X.iloc[tr_idx], X.iloc[va_idx]
        ytr, yva = y[tr_idx], y[va_idx]

        for i, sp in enumerate(cb_specs):
            m = CatBoostRegressor(**sp)
            m.fit(Pool(Xtr, ytr, cat_features=cat_idx),
                  eval_set=Pool(Xva, yva, cat_features=cat_idx))
            oof[i][va_idx] = m.predict(Xva)

        base = n_cb
        for i, sp in enumerate(lgb_specs):
            m = lgb.LGBMRegressor(**sp)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
            oof[base + i][va_idx] = m.predict(Xva)

        base = n_cb + n_lgb
        for i, sp in enumerate(xgb_specs):
            m = xgb.XGBRegressor(**sp)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            oof[base + i][va_idx] = m.predict(Xva)

        base = n_cb + n_lgb + n_xgb
        for i, sp in enumerate(hgb_specs):
            m = HistGradientBoostingRegressor(**sp)
            m.fit(Xtr, ytr)
            oof[base + i][va_idx] = m.predict(Xva)

    labels = (
        [f"cb[{i}]"  for i in range(n_cb)]  +
        [f"lgb[{i}]" for i in range(n_lgb)] +
        [f"xgb[{i}]" for i in range(n_xgb)] +
        [f"hgb[{i}]" for i in range(n_hgb)]
    )

    print("\nOOF R² per model:")
    for lbl, o in zip(labels, oof):
        print(f"  {lbl}: {r2_score(y, o):.4f}")

    # Optimal blend
    def neg_r2(w):
        w = np.array(w); w = w / w.sum()
        return -r2_score(y, sum(wi * oi for wi, oi in zip(w, oof)))

    res = minimize(neg_r2, np.ones(n_total) / n_total,
                   method="SLSQP",
                   bounds=[(0, 1)] * n_total,
                   constraints={"type": "eq", "fun": lambda w: sum(w) - 1})
    opt_w = res.x / res.x.sum()

    print("\nBlend weights:")
    for lbl, w in zip(labels, opt_w):
        print(f"  {lbl}: {w:.4f}")
    blend_r2 = r2_score(y, sum(w * o for w, o in zip(opt_w, oof)))
    print(f"Blended OOF R²: {blend_r2:.4f}  score: {max(0, 100*blend_r2):.2f}")

    # Full-data training
    print("\nFull-data training …")
    for i, sp in enumerate(cb_specs):
        m = CatBoostRegressor(**sp)
        m.fit(Pool(X, y, cat_features=cat_idx))
        full[i] = m.predict(X_test)
        print(f"  cb[{i}] done")

    base = n_cb
    for i, sp in enumerate(lgb_specs):
        m = lgb.LGBMRegressor(**sp)
        m.fit(X, y)
        full[base + i] = m.predict(X_test)
        print(f"  lgb[{i}] done")

    base = n_cb + n_lgb
    for i, sp in enumerate(xgb_specs):
        sp2 = {k: v for k, v in sp.items() if k != "early_stopping_rounds"}
        sp2["n_estimators"] = 1500
        m = xgb.XGBRegressor(**sp2)
        m.fit(X, y, verbose=False)
        full[base + i] = m.predict(X_test)
        print(f"  xgb[{i}] done")

    base = n_cb + n_lgb + n_xgb
    for i, sp in enumerate(hgb_specs):
        m = HistGradientBoostingRegressor(**sp)
        m.fit(X, y)
        full[base + i] = m.predict(X_test)
        print(f"  hgb[{i}] done")

    final = np.clip(sum(w * t for w, t in zip(opt_w, full)), 0, 1)
    return final


def main():
    print("Loading data …")
    train = pd.read_csv(DATA / "train.csv")
    test  = pd.read_csv(DATA / "test.csv")

    print("Building features …")
    tr_fe, te_fe, feats = build_features(train, test)
    X      = tr_fe[feats].reset_index(drop=True)
    y      = tr_fe["demand"].values
    X_test = te_fe[feats].reset_index(drop=True)
    cat_cols = ["RoadType", "LargeVehicles", "Landmarks", "Weather"]
    cat_idx  = [feats.index(c) for c in cat_cols if c in feats]

    print(f"\nFeatures: {len(feats)}  |  Train: {len(X):,}  |  Test: {len(X_test):,}")
    print("Libraries: XGBoost + LightGBM + CatBoost + HGBR\n")

    final = get_oof_and_full(X, y, X_test, cat_idx)

    print(f"\nPrediction mean: {final.mean():.4f}  range: [{final.min():.4f}, {final.max():.4f}]")
    sub = pd.DataFrame({"Index": test["Index"], "demand": final})
    assert len(sub) == 41778
    sub.to_csv(SUBMISSIONS_DIR / "submission.csv", index=False)
    print(f"✓  submission.csv written ({len(sub):,} rows)")


if __name__ == "__main__":
    main()
