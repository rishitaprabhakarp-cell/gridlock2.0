#!/usr/bin/env python3
"""
Model-hybrid probe — keep proven day-48 copy where it's strong, swap in a
feature CatBoost where copy is known-weak.

Evidence (validate-style, day48 -> held-out day49 night):
    pure day-48 copy   R2 = 0.49
    feature CatBoost   R2 = 0.76   (+0.27)

Copy is strong on daytime exact matches (your 90.96 comes from there) but weak
on (a) hour-2 boundary rows and (b) cells with no exact day-48 match. This probe
routes each segment to its best estimator and emits two variants:

    probe_F_model_hard.csv   copy for daytime-exact; model for h2 + no-exact
    probe_G_model_all.csv    model everywhere (upper-bound on model usefulness)

Run:  python probe_model_hybrid.py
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

warnings.filterwarnings("ignore")

CAT = ["RoadType", "LargeVehicles", "Landmarks", "Weather"]
FEATS = ["geo_te", "tmin", "hh", "mm", "NumberofLanes", "Temperature",
         "RoadType", "LargeVehicles", "Landmarks", "Weather"]


def prep(df: pd.DataFrame, geo_te: pd.Series, gm: float, temp_med: float) -> pd.DataFrame:
    df = df.copy()
    df["Temperature"] = pd.to_numeric(df["Temperature"], errors="coerce").fillna(temp_med)
    df["NumberofLanes"] = pd.to_numeric(df["NumberofLanes"], errors="coerce").fillna(-1)
    df["hh"] = df["timestamp"].str.split(":").str[0].astype(int)
    df["mm"] = df["timestamp"].str.split(":").str[1].astype(int)
    df["tmin"] = df["hh"] * 60 + df["mm"]
    for c in CAT + ["geohash"]:
        df[c] = df[c].fillna("NA").astype(str)
    df["geo_te"] = df["geohash"].map(geo_te).fillna(gm)
    return df


def main() -> None:
    print("Loading …")
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    d48 = train[train["day"] == 48]
    d49 = train[train["day"] == 49]

    gm = float(train["demand"].mean())
    geo_te = d48.groupby("geohash")["demand"].mean()
    temp_med = pd.to_numeric(d48["Temperature"], errors="coerce").median()

    tr = prep(train, geo_te, gm, temp_med)            # train on day48 + day49 night
    te = prep(test, geo_te, gm, temp_med)
    cat_idx = [FEATS.index(c) for c in CAT]

    # up-weight day-49 rows so the model calibrates toward the test day level
    w = np.where(tr["day"].values == 49, 30.0, 1.0)

    print("Training feature CatBoost (day48 + day49-night, day49 up-weighted) …")
    model = CatBoostRegressor(
        iterations=2000, learning_rate=0.04, depth=8, l2_leaf_reg=3,
        loss_function="RMSE", random_seed=42, verbose=False,
    )
    model.fit(Pool(tr[FEATS], tr["demand"].values, weight=w, cat_features=cat_idx))
    model_pred = np.clip(model.predict(te[FEATS]), 0, 1)

    # proven day-48 copy with hierarchical fallback
    exact = d48.groupby(["geohash", "timestamp"])["demand"].mean()
    d48h = d48.copy()
    d48h["hh"] = d48h["timestamp"].str.split(":").str[0].astype(int)
    geo_hour = d48h.groupby(["geohash", "hh"])["demand"].mean()
    geo_mean = d48.groupby("geohash")["demand"].mean()
    hour_mean = d48h.groupby("hh")["demand"].mean()

    te["has_exact"] = te.set_index(["geohash", "timestamp"]).index.isin(exact.index)
    copy = te.set_index(["geohash", "timestamp"]).index.map(exact)
    copy = pd.Series(copy, index=te.index, dtype="float64")
    copy = copy.fillna(pd.Series(te.set_index(["geohash", "hh"]).index.map(geo_hour),
                                 index=te.index, dtype="float64"))
    copy = copy.fillna(te["geohash"].map(geo_mean)).fillna(te["hh"].map(hour_mean)).fillna(gm)
    copy = np.clip(copy.values, 0, 1)

    is_h2 = (te["hh"] == 2).values
    weak = is_h2 | (~te["has_exact"].values)        # segments where copy is known-weak

    # ── Probe F: copy on strong segments, model on weak segments ──
    F = np.where(weak, model_pred, copy)
    # ── Probe G: model everywhere ──
    G = model_pred

    for name, pred in [("probe_F_model_hard.csv", F), ("probe_G_model_all.csv", G)]:
        sub = pd.DataFrame({"Index": test["Index"], "demand": np.clip(pred, 0, 1)})
        assert len(sub) == len(test)
        sub.to_csv(PROBES_DIR / name, index=False)
        print(f"  ✓ {name:<26} mean={pred.mean():.4f} std={pred.std():.4f}")

    n_weak = int(weak.sum())
    print(f"\nProbe F routes {n_weak:,} weak rows ({100*n_weak/len(te):.1f}%) to the model:")
    print(f"  hour-2 rows      : {int(is_h2.sum()):,}")
    print(f"  no-exact rows    : {int((~te['has_exact']).sum()):,}")
    print(f"  daytime-exact (kept as copy): {int((~weak).sum()):,}")
    print("\nSuggested submit order: F first (low-risk targeted swap), then G (model-only upper bound).")


if __name__ == "__main__":
    main()
