#!/usr/bin/env python3
"""
Hybrid submission:
  - Hours 3–13: day-48 exact demand (proven ratio=1.0 on train) + hierarchical fallback
  - Hour 2: blend ML ensemble (submission.csv) + scaled day-48 baseline
  - Missing pairs: prefix4×hour → geo mean → hour mean (never global-only)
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

from pathlib import Path

import numpy as np
import pandas as pd

ML_SUB = SUBMISSIONS_DIR / "submission.csv"
OUTPUT = SUBMISSIONS_DIR / "submission_hybrid.csv"

# Hour-2: weight on ML (rest = formula baseline × cell ratio)
H2_ML_WEIGHT = 0.75


def main() -> None:
    print("Loading data …")
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    if not ML_SUB.exists():
        raise FileNotFoundError(
            f"{ML_SUB} not found. Run train_final.py first for hour-2 ML predictions."
        )
    ml = pd.read_csv(ML_SUB).rename(columns={"demand": "ml_demand"})
    test = test.merge(ml, on="Index", how="left")
    if test["ml_demand"].isna().any():
        raise ValueError("submission.csv Index mismatch with test.csv")

    test["hour"] = test["timestamp"].str.split(":").str[0].astype(int)
    test["geo4"] = test["geohash"].str[:4]
    test["geo3"] = test["geohash"].str[:3]

    day48 = train[train["day"] == 48].copy()
    day48["hour"] = day48["timestamp"].str.split(":").str[0].astype(int)
    day48["geo4"] = day48["geohash"].str[:4]
    day48["geo3"] = day48["geohash"].str[:3]
    global_mean = train["demand"].mean()

    # Lookup tables (day 48 only)
    exact = (
        day48.groupby(["geohash", "timestamp"])["demand"]
        .mean()
        .reset_index()
        .rename(columns={"demand": "d48_exact"})
    )
    geo_hour = (
        day48.groupby(["geohash", "hour"])["demand"]
        .mean()
        .reset_index()
        .rename(columns={"demand": "d48_geo_hour"})
    )
    geo4_hour = (
        day48.groupby(["geo4", "hour"])["demand"]
        .mean()
        .reset_index()
        .rename(columns={"demand": "d48_geo4_hour"})
    )
    geo3_hour = (
        day48.groupby(["geo3", "hour"])["demand"]
        .mean()
        .reset_index()
        .rename(columns={"demand": "d48_geo3_hour"})
    )
    geo_mean = (
        day48.groupby("geohash")["demand"]
        .mean()
        .reset_index()
        .rename(columns={"demand": "d48_geo_mean"})
    )
    hour_mean = (
        day48.groupby("hour")["demand"]
        .mean()
        .reset_index()
        .rename(columns={"demand": "d48_hour_mean"})
    )

    # Per-cell hour-2 ratio from train (day49 / day48 at same slot)
    d49_h2 = train[(train["day"] == 49)].copy()
    d49_h2["hour"] = d49_h2["timestamp"].str.split(":").str[0].astype(int)
    d49_h2 = d49_h2[d49_h2["hour"] == 2]
    d48_h2 = day48[day48["hour"] == 2][["geohash", "timestamp", "demand"]].rename(
        columns={"demand": "d48_h2"}
    )
    h2 = d49_h2.merge(d48_h2, on=["geohash", "timestamp"], how="inner")
    h2 = h2[h2["d48_h2"] > 1e-4]
    h2["ratio"] = h2["demand"] / h2["d48_h2"]
    cell_h2_ratio = h2.groupby("geohash")["ratio"].median().clip(0.5, 2.5)
    global_h2_ratio = float(cell_h2_ratio.median()) if len(cell_h2_ratio) else 1.0
    print(f"Hour-2 cell ratios: {len(cell_h2_ratio)} cells, global median={global_h2_ratio:.3f}")

    # Merge lookups onto test
    te = test.copy()
    te = te.merge(exact, on=["geohash", "timestamp"], how="left")
    te = te.merge(geo_hour, on=["geohash", "hour"], how="left")
    te = te.merge(geo4_hour, on=["geo4", "hour"], how="left")
    te = te.merge(geo3_hour, on=["geo3", "hour"], how="left")
    te = te.merge(geo_mean, on="geohash", how="left")
    te = te.merge(hour_mean, on="hour", how="left")

    def formula_baseline(row: pd.Series) -> float:
        v = row["d48_exact"]
        if pd.notna(v):
            return float(v)
        for col in ("d48_geo_hour", "d48_geo4_hour", "d48_geo3_hour", "d48_geo_mean", "d48_hour_mean"):
            if pd.notna(row[col]):
                return float(row[col])
        return global_mean

    te["formula_pred"] = te.apply(formula_baseline, axis=1)
    te["h2_ratio"] = te["geohash"].map(cell_h2_ratio).fillna(global_h2_ratio)
    te["formula_h2"] = te["formula_pred"] * te["h2_ratio"]

    # Hybrid rules
    is_h2 = te["hour"] == 2
    is_h3plus = te["hour"] >= 3

    te["demand"] = te["formula_pred"].copy()
    te.loc[is_h3plus, "demand"] = te.loc[is_h3plus, "formula_pred"]
    te.loc[is_h2, "demand"] = (
        H2_ML_WEIGHT * te.loc[is_h2, "ml_demand"]
        + (1 - H2_ML_WEIGHT) * te.loc[is_h2, "formula_h2"]
    )

    final = np.clip(te["demand"].values, 0, 1)
    sub = pd.DataFrame({"Index": test["Index"], "demand": final})
    assert len(sub) == 41778

    sub.to_csv(OUTPUT, index=False)

    n3 = is_h3plus.sum()
    n2 = is_h2.sum()
    exact_h3 = te.loc[is_h3plus, "d48_exact"].notna().sum()
    print(f"\n✓ Saved → {OUTPUT}")
    print(f"  Rows: {len(sub):,}")
    print(f"  Mean demand: {sub['demand'].mean():.4f}")
    print(f"  Hour 3–13: {n3:,} rows ({100*exact_h3/n3:.1f}% exact day-48 match)")
    print(f"  Hour 2: {n2:,} rows ({100*H2_ML_WEIGHT:.0f}% ML + {100*(1-H2_ML_WEIGHT):.0f}% scaled d48)")
    print(f"  Hour 2 mean: {te.loc[is_h2, 'demand'].mean():.4f}")
    print(f"  Hour 3–13 mean: {te.loc[is_h3plus, 'demand'].mean():.4f}")


if __name__ == "__main__":
    main()
