#!/usr/bin/env python3
"""
Maximum-effort submission (fast):
  1. Re-run proven train_final 4-lib ensemble -> submission.csv
  2. Formula channel: d48_exact × per-cell day49/day48 ratio (vectorized)
  3. Blend 92% ML + 8% formula -> submission_max.csv
"""

from __future__ import annotations


import sys
from pathlib import Path

_scripts_dir = Path(__file__).resolve().parents[1]
if str(_scripts_dir) not in sys.path:
    sys.path.insert(0, str(_scripts_dir))
from _bootstrap import setup
setup()

from src.config import DATA_DIR, SUBMISSIONS_DIR, PROBES_DIR, PROJECT_ROOT

DATA = DATA_DIR

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ML_WEIGHT = 0.92


def formula_channel(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    d48 = train[train["day"] == 48]
    d49 = train[train["day"] == 49]

    exact = d48.groupby(["geohash", "timestamp"])["demand"].mean().reset_index()
    exact.columns = ["geohash", "timestamp", "base"]

    geo_mean = d48.groupby("geohash")["demand"].mean()
    geo_hour = d48.groupby(["geohash", "hour"])["demand"].mean().reset_index()
    d48["hour"] = d48["timestamp"].str.split(":").str[0].astype(int)
    geo_hour = d48.groupby(["geohash", "hour"])["demand"].mean().reset_index()
    geo_hour.columns = ["geohash", "hour", "geo_hour"]
    hour_mean = d48.groupby("hour")["demand"].mean()
    gmean = train["demand"].mean()

    d49["hour"] = d49["timestamp"].str.split(":").str[0].astype(int)
    m = d49.merge(
        d48[d49["hour"] == 2][["geohash", "timestamp", "demand"]].rename(columns={"demand": "b48"}),
        on=["geohash", "timestamp"],
        how="inner",
    )
    m = m[m["b48"] > 1e-4]
    cell_ratio = (m.groupby("geohash").apply(lambda g: (g["demand"] / g["b48"]).median(), include_groups=False))
    cell_ratio = cell_ratio.clip(0.5, 2.5)
    global_ratio = float(cell_ratio.median())

    te = test.copy()
    te["hour"] = te["timestamp"].str.split(":").str[0].astype(int)
    te = te.merge(exact, on=["geohash", "timestamp"], how="left")
    te = te.merge(geo_hour, on=["geohash", "hour"], how="left")
    te["base"] = te["base"].fillna(te["geo_hour"]).fillna(te["geohash"].map(geo_mean)).fillna(
        te["hour"].map(hour_mean)
    ).fillna(gmean)
    te["ratio"] = te["geohash"].map(cell_ratio).fillna(global_ratio)
    return np.clip((te["base"] * te["ratio"]).values, 0, 1)


def main() -> None:
    print("Step 1: train_final ensemble (proven ~90.6+) …")
    r = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts/train/train_final.py")], cwd=PROJECT_ROOT)
    if r.returncode != 0:
        raise SystemExit("train_final.py failed")

    ml = pd.read_csv(SUBMISSIONS_DIR / "submission.csv")
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    print("Step 2: formula channel …")
    form = formula_channel(train, test)

    final = np.clip(ML_WEIGHT * ml["demand"].values + (1 - ML_WEIGHT) * form, 0, 1)
    out = pd.DataFrame({"Index": test["Index"], "demand": final})
    out.to_csv(SUBMISSIONS_DIR / "submission_max.csv", index=False)

    print(f"\n✓ submission_max.csv  mean={final.mean():.4f}")
    print(f"  ({ML_WEIGHT:.0%} ML + {1-ML_WEIGHT:.0%} d48×cell_ratio)")
    print("Also available: submission.csv (pure ML)")


if __name__ == "__main__":
    main()
