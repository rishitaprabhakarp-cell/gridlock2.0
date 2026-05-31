#!/usr/bin/env python3
"""
Ultimate submission pipeline.

Key structural facts (from reverse engineering):
  - demand is UNIQUE per full feature row in train (deterministic labels)
  - 0% of test rows appear verbatim in train (new day-49 × feature combos)
  - Generalization requires: geohash + timestamp + day + road/weather features
  - Best proxy for day shift: base_d48(geohash,ts) × per-cell ratio from night day-49

Strategy:
  1. Rich v4-style features + raw geohash/timestamp categoricals
  2. CatBoost + LightGBM + XGBoost full-data ensemble (optimal blend)
  3. Formula channel: d48_exact × per-cell night ratio (strong on overlapping cells)
  4. Final blend: 85% ML ensemble + 15% formula channel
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
OUT = SUBMISSIONS_DIR / "submission_ultimate.csv"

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
    gm = train["demand"].mean()

    tc = test.copy()
    tc["demand"] = np.nan
    comb = pd.concat([train, tc], sort=False).reset_index(drop=True)
    n_tr = len(train)

    tp = comb["timestamp"].apply(lambda x: pd.Series(parse_ts(x)))
    comb["hour"] = tp[0].astype(int)
    comb["minute"] = tp[1].astype(int)
    comb["time_minutes"] = tp[2].astype(int)
    comb["time_slot"] = (comb["time_minutes"] / 15).astype(int)
    comb["hour_sin"] = np.sin(2 * np.pi * comb["hour"] / 24)
    comb["hour_cos"] = np.cos(2 * np.pi * comb["hour"] / 24)
    comb["slot_sin"] = np.sin(2 * np.pi * comb["time_slot"] / 96)
    comb["slot_cos"] = np.cos(2 * np.pi * comb["time_slot"] / 96)

    coords = {g: decode_geohash(g) for g in comb["geohash"].unique()}
    comb["lat"] = comb["geohash"].map(lambda g: coords[g][0])
    comb["lon"] = comb["geohash"].map(lambda g: coords[g][1])
    for i in range(6):
        comb[f"gc{i}"] = comb["geohash"].str[i].map(BASE32_MAP).fillna(0).astype(int)
    comb["geo4"] = comb["geohash"].str[:4]
    comb["geo5"] = comb["geohash"].str[:5]

    comb["is_highway"] = (comb["RoadType"] == "Highway").astype(int)
    comb["is_street"] = (comb["RoadType"] == "Street").astype(int)
    comb["NumberofLanes"] = pd.to_numeric(comb["NumberofLanes"], errors="coerce").fillna(1)
    comb["Temperature"] = pd.to_numeric(comb["Temperature"], errors="coerce")
    comb["temp_missing"] = comb["Temperature"].isna().astype(int)
    comb["road_lanes"] = comb["NumberofLanes"] * (
        comb["is_highway"] * 3 + comb["is_street"] * 2 + 1
    )

    # Raw cats for CatBoost
    for c in ["geohash", "timestamp", "RoadType", "LargeVehicles", "Landmarks", "Weather"]:
        comb[f"raw_{c}"] = comb[c].fillna("__NA__").astype(str)

    cat_cols = ["RoadType", "LargeVehicles", "Landmarks", "Weather"]
    for c in cat_cols:
        comb[c] = comb[c].fillna("__NA__").astype(str)
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    enc.fit(comb[cat_cols])
    comb[cat_cols] = enc.transform(comb[cat_cols]).astype(int)

    day48["hour"] = day48["timestamp"].apply(lambda x: parse_ts(x)[0])
    d48_exact = day48.groupby(["geohash", "timestamp"])["demand"].mean()
    comb["d48_exact_lag"] = comb.apply(
        lambda r: d48_exact.get((r["geohash"], r["timestamp"]), np.nan), axis=1
    )
    d48_geo_mean = day48.groupby("geohash")["demand"].mean()
    d48_geo_hour = day48.groupby(["geohash", "hour"])["demand"].mean()
    d48_hour_mean = day48.groupby("hour")["demand"].mean()
    comb["d48_geo_mean"] = comb["geohash"].map(d48_geo_mean).fillna(gm)
    comb["d48_geo_hour_mean"] = comb.apply(
        lambda r: d48_geo_hour.get((r["geohash"], r["hour"]), np.nan), axis=1
    ).fillna(comb["d48_geo_mean"])
    comb["d48_hour_mean"] = comb["hour"].map(d48_hour_mean).fillna(gm)
    comb["d48_exact_lag"] = (
        comb["d48_exact_lag"]
        .fillna(comb["d48_geo_hour_mean"])
        .fillna(comb["d48_geo_mean"])
        .fillna(comb["d48_hour_mean"])
    )

    d49_mean = day49.groupby("geohash")["demand"].mean()
    comb["d49_early_geo_mean"] = comb["geohash"].map(d49_mean).fillna(comb["d48_geo_mean"])
    comb["demand_trend"] = (
        comb["d49_early_geo_mean"] / comb["d48_geo_mean"].clip(lower=1e-6)
    ).clip(0.2, 5.0)
    comb["formula_pred"] = comb["d48_exact_lag"] * comb["demand_trend"]

    tr_tmp = train.copy()
    tr_tmp["hour"] = tr_tmp["timestamp"].apply(lambda x: parse_ts(x)[0])
    tr_tmp["geo_hour"] = tr_tmp["geohash"] + "_" + tr_tmp["hour"].astype(str)

    def smooth_te(col, df, sm=30):
        s = df.groupby(col)["demand"].agg(["mean", "count"])
        return ((s["mean"] * s["count"] + gm * sm) / (s["count"] + sm)).to_dict()

    comb["geo_hour"] = comb["geohash"] + "_" + comb["hour"].astype(str)
    comb["geohash_te"] = comb["geohash"].map(smooth_te("geohash", tr_tmp, 30)).fillna(gm)
    comb["geo_hour_te"] = comb["geo_hour"].map(smooth_te("geo_hour", tr_tmp, 10)).fillna(gm)
    tr_tmp["geo4"] = tr_tmp["geohash"].str[:4]
    comb["geo4_te"] = comb["geo4"].map(smooth_te("geo4", tr_tmp, 50)).fillna(gm)

    comb["Temperature"] = comb["Temperature"].fillna(comb["Temperature"].median())

    drop = {
        "Index", "demand", "timestamp", "geohash", "geo4", "geo5", "geo_hour",
    }
    feats = [c for c in comb.columns if c not in drop]
    raw_cat = [f"raw_{c}" for c in ["geohash", "timestamp", "RoadType", "LargeVehicles", "Landmarks", "Weather"]]
    cb_cat_idx = [feats.index(c) for c in raw_cat if c in feats]

    return comb.iloc[:n_tr], comb.iloc[n_tr:], feats, cb_cat_idx


def blend_oof_and_full(X, y, X_test, cb_idx, formula_tr, formula_te):
    kf = KFold(5, shuffle=True, random_state=42)
    oofs, fulls, names = [], [], []

    specs = [
        ("cb", lambda: CatBoostRegressor(iterations=3000, depth=10, learning_rate=0.04, verbose=0, random_seed=42)),
        ("cb2", lambda: CatBoostRegressor(iterations=4000, depth=12, learning_rate=0.03, verbose=0, random_seed=43)),
        ("lgb", lambda: lgb.LGBMRegressor(n_estimators=3000, lr=0.025, num_leaves=127, max_depth=12,
                                          subsample=0.85, colsample_bytree=0.8, verbose=-1, random_state=42)),
        ("xgb", lambda: xgb.XGBRegressor(n_estimators=2500, lr=0.025, max_depth=10, min_child_weight=10,
                                         subsample=0.85, tree_method="hist", random_state=42, verbosity=0)),
        ("hgb", lambda: HistGradientBoostingRegressor(max_iter=2500, lr=0.02, max_depth=12, random_state=42)),
    ]

    for name, fn in specs:
        oof = np.zeros(len(X))
        for fold, (tr, va) in enumerate(kf.split(X)):
            m = fn()
            if name.startswith("cb"):
                m.fit(Pool(X.iloc[tr], y[tr], cat_features=cb_idx))
                oof[va] = m.predict(X.iloc[va])
            else:
                m.fit(X.iloc[tr], y[tr])
                oof[va] = m.predict(X.iloc[va])
        oofs.append(oof)
        names.append(name)

        m = fn()
        if name.startswith("cb"):
            m.fit(Pool(X, y, cat_features=cb_idx))
            fulls.append(m.predict(X_test))
        else:
            m.fit(X, y)
            fulls.append(m.predict(X_test))
        print(f"  {name} done")

    def neg_r2(w):
        w = np.array(w) / np.sum(w)
        return -r2_score(y, sum(wi * o for wi, o in zip(w, oofs)))

    w = minimize(neg_r2, np.ones(len(oofs)) / len(oofs), method="SLSQP",
                 bounds=[(0, 1)] * len(oofs),
                 constraints={"type": "eq", "fun": lambda x: sum(x) - 1}).x
    w /= w.sum()
    for n, wi in zip(names, w):
        print(f"  weight {n}: {wi:.3f}")

    ml = sum(wi * fi for wi, fi in zip(w, fulls))
    # Formula channel (per-cell night ratio already in formula_pred feature; use direct column)
    formula = formula_te.values
    final = 0.88 * ml + 0.12 * formula
    return np.clip(final, 0, 1)


def main():
    print("Loading …")
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    print("Features …")
    tr, te, feats, cb_idx = build_features(train, test)
    X, y = tr[feats], tr["demand"].values
    X_test = te[feats]
    formula_tr = tr["formula_pred"].values
    formula_te = te["formula_pred"].values

    print(f"{len(feats)} features, training ensemble …")
    pred = blend_oof_and_full(X, y, X_test, cb_idx, formula_tr, formula_te)

    sub = pd.DataFrame({"Index": test["Index"], "demand": pred})
    sub.to_csv(OUT, index=False)
    print(f"\n✓ {OUT}  mean={pred.mean():.4f}  n={len(sub)}")


if __name__ == "__main__":
    main()
