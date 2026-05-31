#!/usr/bin/env python3
"""Predict demand as day-48 baseline + learned delta (residual model)."""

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

import lightgbm as lgb
import numpy as np
import pandas as pd

OUTPUT = SUBMISSIONS_DIR / "submission_residual_delta.csv"


def main() -> None:
    print("Loading datasets...")
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    # Align current day with previous day (day N vs day N-1)
    train_current = train[train["day"] > train["day"].min()].copy()
    train_previous = train[
        ["geohash", "timestamp", "day", "demand", "Weather", "Temperature"]
    ].copy()
    train_previous["day"] = train_previous["day"] + 1
    train_previous = train_previous.rename(
        columns={
            "demand": "prev_demand",
            "Weather": "prev_weather",
            "Temperature": "prev_temp",
        }
    )

    train_merged = train_current.merge(
        train_previous, on=["geohash", "timestamp", "day"], how="inner"
    )
    train_merged["demand_delta"] = train_merged["demand"] - train_merged["prev_demand"]

    features = [
        "prev_demand",
        "NumberofLanes",
        "Temperature",
        "prev_temp",
        "RoadType",
        "Weather",
        "prev_weather",
    ]
    cat_cols = ["RoadType", "Weather", "prev_weather"]

    train_merged["NumberofLanes"] = pd.to_numeric(train_merged["NumberofLanes"], errors="coerce")
    test["NumberofLanes"] = pd.to_numeric(test["NumberofLanes"], errors="coerce")
    train_merged["Temperature"] = pd.to_numeric(train_merged["Temperature"], errors="coerce")
    train_merged["prev_temp"] = pd.to_numeric(train_merged["prev_temp"], errors="coerce")

    med_temp = train_merged["Temperature"].median()
    med_prev = train_merged["prev_temp"].median()
    med_lanes = train_merged["NumberofLanes"].median()
    train_merged["Temperature"] = train_merged["Temperature"].fillna(med_temp)
    train_merged["prev_temp"] = train_merged["prev_temp"].fillna(med_prev)
    train_merged["NumberofLanes"] = train_merged["NumberofLanes"].fillna(med_lanes)

    for col in ["RoadType", "Weather"]:
        train_merged[col] = train_merged[col].fillna("__MISSING__").astype("category")
        test[col] = test[col].fillna("__MISSING__").astype("category")
    train_merged["prev_weather"] = train_merged["prev_weather"].fillna("__MISSING__").astype("category")

    X_train = train_merged[features]
    y_train = train_merged["demand_delta"]

    print(f"Residual training rows: {len(train_merged):,}  (day pairs with overlap)")
    print(f"Delta mean: {y_train.mean():.6f}  std: {y_train.std():.6f}")

    print("Training residual LightGBM...")
    model = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=5,
        num_leaves=31,
        random_state=42,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    # Day 48 baseline for test (day 49)
    day_48 = train[train["day"] == 48][
        ["geohash", "timestamp", "demand", "Weather", "Temperature"]
    ].copy()
    day_48 = day_48.rename(
        columns={
            "demand": "prev_demand",
            "Weather": "prev_weather",
            "Temperature": "prev_temp",
        }
    )

    test_merged = test.merge(day_48, on=["geohash", "timestamp"], how="left")

    global_mean = train["demand"].mean()
    geo_mean = train[train["day"] == 48].groupby("geohash")["demand"].mean()

    missing = test_merged["prev_demand"].isna().sum()
    if missing:
        print(f"Filling {missing} missing prev_demand with geohash then global mean...")
        test_merged["prev_demand"] = test_merged["prev_demand"].fillna(
            test_merged["geohash"].map(geo_mean)
        )
        test_merged["prev_demand"] = test_merged["prev_demand"].fillna(global_mean)
        test_merged["prev_temp"] = test_merged["prev_temp"].fillna(med_temp)
        test_merged["prev_weather"] = test_merged["prev_weather"].fillna("__MISSING__")

    test_merged["NumberofLanes"] = pd.to_numeric(
        test_merged["NumberofLanes"], errors="coerce"
    ).fillna(med_lanes)
    test_merged["Temperature"] = pd.to_numeric(
        test_merged["Temperature"], errors="coerce"
    ).fillna(med_temp)
    test_merged["prev_temp"] = pd.to_numeric(
        test_merged["prev_temp"], errors="coerce"
    ).fillna(med_temp)

    for col in cat_cols:
        if col in test_merged.columns:
            test_merged[col] = test_merged[col].fillna("__MISSING__").astype("category")

    X_test = test_merged[features]
    predicted_deltas = model.predict(X_test)
    final_predictions = np.clip(
        test_merged["prev_demand"].values + predicted_deltas, 0, 1
    )

    submission = pd.DataFrame({"Index": test["Index"], "demand": final_predictions})
    assert len(submission) == 41778
    submission.to_csv(OUTPUT, index=False)

    print(f"\nSaved → {OUTPUT}")
    print(f"Rows: {len(submission):,}")
    print(f"Mean demand: {submission['demand'].mean():.4f}")
    print(f"Range: [{submission['demand'].min():.4f}, {submission['demand'].max():.4f}]")


if __name__ == "__main__":
    main()
