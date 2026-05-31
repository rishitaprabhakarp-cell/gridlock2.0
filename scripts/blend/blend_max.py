#!/usr/bin/env python3

import sys
from pathlib import Path

_scripts_dir = Path(__file__).resolve().parents[1]
if str(_scripts_dir) not in sys.path:
    sys.path.insert(0, str(_scripts_dir))
from _bootstrap import setup
setup()

from src.config import DATA_DIR, SUBMISSIONS_DIR, PROBES_DIR

DATA = DATA_DIR

import numpy as np
import pandas as pd
from pathlib import Path

ML_WEIGHT = 0.92

train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
ml = pd.read_csv(SUBMISSIONS_DIR / "submission.csv")

d48 = train[train["day"] == 48].copy()
d49 = train[train["day"] == 49].copy()
d48["hour"] = d48["timestamp"].str.split(":").str[0].astype(int)
d49["hour"] = d49["timestamp"].str.split(":").str[0].astype(int)

exact = d48.groupby(["geohash", "timestamp"])["demand"].mean().reset_index()
exact.columns = ["geohash", "timestamp", "base"]
geo_mean = d48.groupby("geohash")["demand"].mean()
geo_hour = d48.groupby(["geohash", "hour"])["demand"].mean().reset_index()
geo_hour.columns = ["geohash", "hour", "geo_hour"]
hour_mean = d48.groupby("hour")["demand"].mean()
gmean = train["demand"].mean()

d48_h2 = d48[d48["hour"] == 2][["geohash", "timestamp", "demand"]].rename(columns={"demand": "b48"})
m = d49.merge(d48_h2, on=["geohash", "timestamp"], how="inner")
m = m[m["b48"] > 1e-4]
cell_ratio = m.groupby("geohash").apply(lambda g: (g["demand"] / g["b48"]).median(), include_groups=False).clip(0.5, 2.5)
global_ratio = float(cell_ratio.median())

te = test.copy()
te["hour"] = te["timestamp"].str.split(":").str[0].astype(int)
te = te.merge(exact, on=["geohash", "timestamp"], how="left")
te = te.merge(geo_hour, on=["geohash", "hour"], how="left")
te["base"] = (
    te["base"].fillna(te["geo_hour"]).fillna(te["geohash"].map(geo_mean)).fillna(te["hour"].map(hour_mean)).fillna(gmean)
)
te["ratio"] = te["geohash"].map(cell_ratio).fillna(global_ratio)
form = np.clip((te["base"] * te["ratio"]).values, 0, 1)

final = np.clip(ML_WEIGHT * ml["demand"].values + (1 - ML_WEIGHT) * form, 0, 1)
pd.DataFrame({"Index": test["Index"], "demand": final}).to_csv(SUBMISSIONS_DIR / "submission_max.csv", index=False)
print(f"submission_max.csv  mean={final.mean():.4f}  ({ML_WEIGHT:.0%} ML + formula)")
