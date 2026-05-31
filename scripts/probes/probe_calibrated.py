#!/usr/bin/env python3
"""
Calibrated-fallback probe — keep the proven day-48 copy backbone untouched,
and improve ONLY the genuinely-missing rows with a day-48-level model.

Lessons banked from the leaderboard:
    probe C (scale x1.64)        -> 60.94   (never push above day-48 level)
    probe F (night-cal model)    -> 80.09   (night up-weight inflates daytime)
    hybrid (copy + h2 ML blend)  -> 90.96   (copy backbone is correct)

=> The model in F failed because of day-49 night up-weighting, not the idea.
   A day-48-calibrated model predicts at the daytime level, which is right.

This emits two low-risk variants that DO NOT inflate:

    probe_H_calib_fallback.csv  copy for every exact match (all hours);
                                day-48-calibrated CatBoost ONLY for no-exact rows.
    probe_I_pure_copy.csv       day-48 copy everywhere incl. hour 2 (== probe A,
                                regenerated here with the H fallback chain).

Run:  python probe_calibrated.py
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
FEATS = ["geo_te", "geo4_te", "tmin", "hh", "mm", "NumberofLanes", "Temperature",
         "RoadType", "LargeVehicles", "Landmarks", "Weather"]


def prep(df, geo_te, geo4_te, gm, temp_med):
    df = df.copy()
    df["Temperature"] = pd.to_numeric(df["Temperature"], errors="coerce").fillna(temp_med)
    df["NumberofLanes"] = pd.to_numeric(df["NumberofLanes"], errors="coerce").fillna(-1)
    df["hh"] = df["timestamp"].str.split(":").str[0].astype(int)
    df["mm"] = df["timestamp"].str.split(":").str[1].astype(int)
    df["tmin"] = df["hh"] * 60 + df["mm"]
    df["geo4"] = df["geohash"].str[:4]
    for c in CAT + ["geohash"]:
        df[c] = df[c].fillna("NA").astype(str)
    df["geo_te"] = df["geohash"].map(geo_te).fillna(gm)
    df["geo4_te"] = df["geo4"].map(geo4_te).fillna(gm)
    return df


def main() -> None:
    print("Loading …")
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    d48 = train[train["day"] == 48]

    gm = float(d48["demand"].mean())
    geo_te = d48.groupby("geohash")["demand"].mean()
    geo4_te = d48.assign(geo4=d48["geohash"].str[:4]).groupby("geo4")["demand"].mean()
    temp_med = pd.to_numeric(d48["Temperature"], errors="coerce").median()

    # ── day-48-calibrated model (NO day-49 up-weight -> stays at daytime level) ──
    tr = prep(d48, geo_te, geo4_te, gm, temp_med)
    te = prep(test, geo_te, geo4_te, gm, temp_med)
    cat_idx = [FEATS.index(c) for c in CAT]

    print("Training day-48-calibrated CatBoost (no inflation) …")
    model = CatBoostRegressor(
        iterations=2000, learning_rate=0.04, depth=8, l2_leaf_reg=3,
        loss_function="RMSE", random_seed=42, verbose=False,
    )
    model.fit(Pool(tr[FEATS], tr["demand"].values, cat_features=cat_idx))
    model_pred = np.clip(model.predict(te[FEATS]), 0, 1)

    # ── proven day-48 copy with hierarchical fallback ──
    exact = d48.groupby(["geohash", "timestamp"])["demand"].mean()
    d48h = d48.assign(hh=d48["timestamp"].str.split(":").str[0].astype(int))
    geo_hour = d48h.groupby(["geohash", "hh"])["demand"].mean()
    hour_mean = d48h.groupby("hh")["demand"].mean()

    has_exact = te.set_index(["geohash", "timestamp"]).index.isin(exact.index)
    copy = pd.Series(te.set_index(["geohash", "timestamp"]).index.map(exact),
                     index=te.index, dtype="float64")
    copy_hier = copy.fillna(pd.Series(te.set_index(["geohash", "hh"]).index.map(geo_hour),
                                      index=te.index, dtype="float64"))
    copy_hier = copy_hier.fillna(te["geohash"].map(geo_te)) \
                         .fillna(te["geo4"].map(geo4_te)) \
                         .fillna(te["hh"].map(hour_mean)).fillna(gm)

    # ── Probe H: exact -> copy ; no-exact -> day-48-calibrated model ──
    H = np.where(has_exact, copy.fillna(0).values, model_pred)
    H = np.clip(H, 0, 1)

    # ── Probe I: pure copy everywhere (exact, else hierarchical lookup) ──
    I = np.clip(copy_hier.values, 0, 1)

    for name, pred in [("probe_H_calib_fallback.csv", H), ("probe_I_pure_copy.csv", I)]:
        sub = pd.DataFrame({"Index": test["Index"], "demand": np.clip(pred, 0, 1)})
        assert len(sub) == len(test)
        sub.to_csv(PROBES_DIR / name, index=False)
        print(f"  ✓ {name:<28} mean={pred.mean():.4f} std={pred.std():.4f} "
              f"max={pred.max():.3f}")

    n_noexact = int((~has_exact).sum())
    print(f"\nProbe H: {int(has_exact.sum()):,} exact rows kept as copy; "
          f"{n_noexact:,} no-exact rows -> day-48-calibrated model (NOT inflated).")
    print("Probe I: pure day-48 copy everywhere (sanity floor; should be ~hybrid level).")
    print(f"model_pred mean on no-exact rows = {model_pred[~has_exact].mean():.4f} "
          f"(vs copy-hier {copy_hier[~has_exact].mean():.4f})")


if __name__ == "__main__":
    main()
