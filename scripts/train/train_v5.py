#!/usr/bin/env python3
"""
Traffic Demand Prediction v5
============================
Key findings from prior iterations:
  - Full-data training > CV-averaged (full=90.96, cv-avg=90.60)
  - geo_ts_mean (exact slot lookup) hurts online (-5 pts) → excluded
  - d49_early_geo_mean is the most important NEW feature
  - demand_trend (d49/d48 ratio) corrects day-level shift
  - Hierarchical lag fallback beats global-mean fallback

This script:
  1. Uses all the best features from v4 + new interaction features
  2. Trains every model on the FULL dataset (no CV averaging)
  3. Averages across many diverse configs for robustness
  4. Uses CatBoost (no libomp needed) + multiple HGBR configs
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
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# Geohash decoder
# ─────────────────────────────────────────────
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


def parse_ts(t: str) -> tuple[int, int, int]:
    try:
        h, m = map(int, str(t).split(":"))
        return h, m, h * 60 + m
    except Exception:
        return 0, 0, 0


# ─────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────

def build_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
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
    combined["is_peak"]      = combined["hour"].between(8, 14).astype(int)
    combined["is_morning"]   = combined["hour"].between(5, 9).astype(int)
    combined["is_evening"]   = combined["hour"].between(17, 20).astype(int)

    # ── Geohash coords + char features ────────
    coords = {g: decode_geohash(g) for g in combined["geohash"].unique()}
    combined["lat"]     = combined["geohash"].map(lambda g: coords[g][0])
    combined["lon"]     = combined["geohash"].map(lambda g: coords[g][1])
    combined["lat_lon"] = combined["lat"] * combined["lon"]
    for i in range(6):
        combined[f"gc{i}"] = combined["geohash"].str[i].map(BASE32_MAP).fillna(0).astype(int)
    combined["geo4"] = combined["geohash"].str[:4]
    combined["geo5"] = combined["geohash"].str[:5]

    # ── Road features ─────────────────────────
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

    # ── Categorical ordinal encoding ──────────
    from sklearn.preprocessing import OrdinalEncoder
    cat_cols = ["RoadType", "LargeVehicles", "Landmarks", "Weather"]
    for c in cat_cols:
        combined[c] = combined[c].astype(str)
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    enc.fit(combined[cat_cols])
    combined[cat_cols] = enc.transform(combined[cat_cols]).astype(int)

    # ── DAY-48 lag features ────────────────────────────────────────────────
    print("  Day-48 lag features …")
    day48["hour"] = day48["timestamp"].apply(lambda x: parse_ts(x)[0])

    # exact slot lookup
    d48_exact = day48.groupby(["geohash", "timestamp"])["demand"].mean()
    combined["d48_exact_lag"] = combined.apply(
        lambda r: d48_exact.get((r["geohash"], r["timestamp"]), np.nan), axis=1
    )
    combined["lag_available"] = combined["d48_exact_lag"].notna().astype(int)

    # cell stats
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

    # hourly stats
    d48_geo_hour = day48.groupby(["geohash", "hour"])["demand"].mean()
    d48_hour_mean = day48.groupby("hour")["demand"].mean()
    combined["d48_geo_hour_mean"] = combined.apply(
        lambda r: d48_geo_hour.get((r["geohash"], r["hour"]), np.nan), axis=1
    )
    combined["d48_hour_mean"] = combined["hour"].map(d48_hour_mean).fillna(global_mean)

    # prefix4 × hour from day-48 (hierarchical fallback)
    day48["geo4"] = day48["geohash"].str[:4]
    d48_geo4_hour = day48.groupby(["geo4", "hour"])["demand"].mean()
    combined["d48_geo4_hour_mean"] = combined.apply(
        lambda r: d48_geo4_hour.get((r["geo4"], r["hour"]), np.nan), axis=1
    )

    # Hierarchical fallback for exact lag:
    # exact → geo_hour → geo4_hour → geo_mean → hour_mean
    combined["d48_exact_lag"] = (
        combined["d48_exact_lag"]
        .fillna(combined["d48_geo_hour_mean"])
        .fillna(combined["d48_geo4_hour_mean"])
        .fillna(combined["d48_geo_mean"])
        .fillna(combined["d48_hour_mean"])
    )
    combined["d48_geo_hour_mean"] = (
        combined["d48_geo_hour_mean"]
        .fillna(combined["d48_geo4_hour_mean"])
        .fillna(combined["d48_geo_mean"])
    )
    combined["d48_geo4_hour_mean"] = combined["d48_geo4_hour_mean"].fillna(
        combined["d48_geo_mean"]
    )

    # ── DAY-49 early-hour features (direct test-day signal) ────────────────
    print("  Day-49 early features …")
    d49_geo_mean = day49.groupby("geohash")["demand"].mean()
    d49_geo_std  = day49.groupby("geohash")["demand"].std().fillna(0)
    combined["d49_early_geo_mean"] = combined["geohash"].map(d49_geo_mean).fillna(
        combined["d48_geo_mean"]
    )
    combined["d49_early_geo_std"] = combined["geohash"].map(d49_geo_std).fillna(0)

    # Demand trend: observed day-49/day-48 ratio per cell
    combined["demand_trend"] = (
        combined["d49_early_geo_mean"] / combined["d48_geo_mean"].clip(lower=1e-6)
    ).clip(0.2, 5.0)

    # KEY INTERACTION: hourly pattern × day-49 trend
    # → best estimate of day-49 daytime demand for this cell at this hour
    combined["d49_adjusted_hour"] = (
        combined["d48_geo_hour_mean"] * combined["demand_trend"]
    )
    combined["d49_adjusted_exact"] = (
        combined["d48_exact_lag"] * combined["demand_trend"]
    )

    # Relative lag (temporal pattern stripped of absolute level)
    combined["lag_relative"] = (
        combined["d48_exact_lag"] / combined["d48_geo_mean"].clip(lower=1e-6)
    ).clip(0, 10)

    # ── Smoothed target encodings ──────────────────────────────────────────
    print("  Target encodings …")

    def smooth_te(col, df, smoothing=30):
        s = df.groupby(col)["demand"].agg(["mean", "count"])
        return ((s["mean"] * s["count"] + global_mean * smoothing) / (s["count"] + smoothing)).to_dict()

    tr_tmp = train.copy()
    tr_tmp["hour"]     = tr_tmp["timestamp"].apply(lambda x: parse_ts(x)[0])
    tr_tmp["geo4"]     = tr_tmp["geohash"].str[:4]
    tr_tmp["geo5"]     = tr_tmp["geohash"].str[:5]
    tr_tmp["geo_hour"] = tr_tmp["geohash"] + "_" + tr_tmp["hour"].astype(str)
    tr_tmp["rl_cat"]   = tr_tmp["RoadType"].astype(str) + "_" + tr_tmp["NumberofLanes"].astype(str)

    combined["geo_hour"] = combined["geohash"] + "_" + combined["hour"].astype(str)
    combined["rl_cat"]   = combined["RoadType"].astype(str) + "_" + combined["NumberofLanes"].astype(str)

    geo_te      = smooth_te("geohash", tr_tmp, 30)
    geo4_te     = smooth_te("geo4",    tr_tmp, 50)
    geo5_te     = smooth_te("geo5",    tr_tmp, 40)
    geo_hour_te = smooth_te("geo_hour", tr_tmp, 10)
    rl_te       = smooth_te("rl_cat",  tr_tmp, 50)

    combined["geohash_te"]  = combined["geohash"].map(geo_te).fillna(global_mean)
    combined["geo4_te"]     = combined["geo4"].map(geo4_te).fillna(global_mean)
    combined["geo5_te"]     = combined["geo5"].map(geo5_te).fillna(global_mean)
    combined["geo_hour_te"] = combined["geo_hour"].map(geo_hour_te).fillna(global_mean)
    combined["rl_te"]       = combined["rl_cat"].map(rl_te).fillna(global_mean)
    combined["geo_freq"]    = combined["geohash"].map(
        train["geohash"].value_counts().to_dict()
    ).fillna(0)

    # Temp fill
    combined["Temperature"] = combined["Temperature"].fillna(combined["Temperature"].median())

    # ── Feature list ──────────────────────────────────────────────────────
    drop = {"Index", "demand", "timestamp", "geohash", "geo4", "geo5",
            "geo_hour", "rl_cat"}
    feats = [c for c in combined.columns if c not in drop]

    tr_out = combined.iloc[:n_tr].copy()
    te_out = combined.iloc[n_tr:].copy()
    return tr_out, te_out, feats


# ─────────────────────────────────────────────
# Model configs
# ─────────────────────────────────────────────

def get_configs():
    hgbr_configs = [
        dict(max_iter=2000, learning_rate=0.02, max_depth=6,
             min_samples_leaf=40, max_leaf_nodes=47, l2_regularization=3.0,
             random_state=42),
        dict(max_iter=2500, learning_rate=0.015, max_depth=7,
             min_samples_leaf=25, max_leaf_nodes=63, l2_regularization=1.5,
             random_state=43),
        dict(max_iter=3000, learning_rate=0.012, max_depth=8,
             min_samples_leaf=15, max_leaf_nodes=95, l2_regularization=0.8,
             random_state=44),
        dict(max_iter=2000, learning_rate=0.02, max_depth=6,
             min_samples_leaf=40, max_leaf_nodes=47, l2_regularization=3.0,
             random_state=99),
    ]

    cb_configs = [
        dict(iterations=2000, learning_rate=0.04, depth=7, l2_leaf_reg=3,
             random_seed=42, verbose=False),
        dict(iterations=2000, learning_rate=0.03, depth=8, l2_leaf_reg=2,
             random_seed=43, verbose=False),
        dict(iterations=2500, learning_rate=0.025, depth=7, l2_leaf_reg=4,
             random_seed=44, verbose=False),
        dict(iterations=1500, learning_rate=0.05, depth=6, l2_leaf_reg=5,
             random_seed=45, verbose=False),
    ]

    return hgbr_configs, cb_configs


# ─────────────────────────────────────────────
# OOF (for weight optimisation only)
# ─────────────────────────────────────────────

def get_oof_preds(X, y, X_test, hgbr_cfgs, cb_cfgs, cat_idx):
    """5-fold OOF used only to find optimal blend weights; full-data models do the actual test preds."""
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_hgbr = [np.zeros(len(X)) for _ in hgbr_cfgs]
    oof_cb   = [np.zeros(len(X)) for _ in cb_cfgs]

    for fold, (tr, va) in enumerate(kf.split(X), 1):
        print(f"  OOF fold {fold}/5 …")
        for i, cfg in enumerate(hgbr_cfgs):
            m = HistGradientBoostingRegressor(**cfg)
            m.fit(X.iloc[tr], y[tr])
            oof_hgbr[i][va] = m.predict(X.iloc[va])

        for i, cfg in enumerate(cb_cfgs):
            m = CatBoostRegressor(**cfg)
            m.fit(Pool(X.iloc[tr], y[tr], cat_features=cat_idx))
            oof_cb[i][va] = m.predict(X.iloc[va])

    return oof_hgbr, oof_cb


# ─────────────────────────────────────────────
# Full-data train
# ─────────────────────────────────────────────

def train_full(X, y, X_test, hgbr_cfgs, cb_cfgs, cat_idx):
    test_hgbr, test_cb = [], []

    print("\nFull-data HGBR …")
    for i, cfg in enumerate(hgbr_cfgs):
        m = HistGradientBoostingRegressor(**cfg)
        m.fit(X, y)
        test_hgbr.append(m.predict(X_test))
        print(f"  hgbr[{i}] done")

    print("\nFull-data CatBoost …")
    for i, cfg in enumerate(cb_cfgs):
        m = CatBoostRegressor(**cfg)
        m.fit(Pool(X, y, cat_features=cat_idx))
        test_cb.append(m.predict(X_test))
        print(f"  catboost[{i}] done")

    return test_hgbr, test_cb


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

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

    hgbr_cfgs, cb_cfgs = get_configs()

    # OOF for weight search
    print("\nOOF cross-validation (for blend weights) …")
    oof_hgbr, oof_cb = get_oof_preds(X, y, X_test, hgbr_cfgs, cb_cfgs, cat_idx)

    all_oof  = oof_hgbr  + oof_cb
    n_models = len(all_oof)

    # Report individual OOF scores
    print("\nIndividual OOF R²:")
    for i, o in enumerate(all_oof):
        label = f"hgbr[{i}]" if i < len(hgbr_cfgs) else f"cb[{i - len(hgbr_cfgs)}]"
        print(f"  {label}: {r2_score(y, o):.4f}")

    # Optimal blend weights via scipy
    def neg_r2(w):
        w = np.array(w); w /= w.sum()
        return -r2_score(y, sum(wi * oi for wi, oi in zip(w, all_oof)))

    res = minimize(neg_r2, np.ones(n_models) / n_models,
                   method="SLSQP",
                   bounds=[(0, 1)] * n_models,
                   constraints={"type": "eq", "fun": lambda w: sum(w) - 1})
    opt_w = res.x / res.x.sum()
    print("\nOptimal blend weights:")
    for i, (w, o) in enumerate(zip(opt_w, all_oof)):
        label = f"hgbr[{i}]" if i < len(hgbr_cfgs) else f"cb[{i - len(hgbr_cfgs)}]"
        print(f"  {label}: {w:.4f}")
    blend_oof = sum(w * o for w, o in zip(opt_w, all_oof))
    print(f"Blended OOF R²: {r2_score(y, blend_oof):.4f}  "
          f"score={max(0, 100*r2_score(y, blend_oof)):.2f}")

    # Full-data training
    test_hgbr, test_cb = train_full(X, y, X_test, hgbr_cfgs, cb_cfgs, cat_idx)
    all_test = test_hgbr + test_cb

    # Apply same optimal weights to test predictions
    final = sum(w * t for w, t in zip(opt_w, all_test))
    final = np.clip(final, 0, 1)

    print(f"\nPrediction mean: {final.mean():.4f}  range: [{final.min():.4f}, {final.max():.4f}]")

    sub = pd.DataFrame({"Index": test["Index"], "demand": final})
    assert len(sub) == 41778
    sub.to_csv(SUBMISSIONS_DIR / "submission.csv", index=False)
    print(f"\n✓  submission.csv written ({len(sub):,} rows)")


if __name__ == "__main__":
    main()
