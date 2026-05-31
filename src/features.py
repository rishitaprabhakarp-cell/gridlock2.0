"""Feature engineering for Bangalore traffic demand prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd

# ──────────────────────────────────────────────
# Geohash decoding (standard base32) -> lat/lon
# ──────────────────────────────────────────────

_GH_BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"
_GH_DECODE = {c: i for i, c in enumerate(_GH_BASE32)}


def _decode_geohash(gh: str) -> tuple[float, float]:
    lat_lo, lat_hi = -90.0, 90.0
    lon_lo, lon_hi = -180.0, 180.0
    is_lon = True
    for ch in gh:
        idx = _GH_DECODE.get(ch)
        if idx is None:
            continue
        for bit in range(4, -1, -1):
            on = (idx >> bit) & 1
            if is_lon:
                mid = (lon_lo + lon_hi) / 2
                if on:
                    lon_lo = mid
                else:
                    lon_hi = mid
            else:
                mid = (lat_lo + lat_hi) / 2
                if on:
                    lat_lo = mid
                else:
                    lat_hi = mid
            is_lon = not is_lon
    return (lat_lo + lat_hi) / 2, (lon_lo + lon_hi) / 2


def add_latlon(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    uniq = pd.Series(out["geohash"].unique())
    coords = {g: _decode_geohash(g) for g in uniq}
    out["lat"] = out["geohash"].map(lambda g: coords[g][0])
    out["lon"] = out["geohash"].map(lambda g: coords[g][1])
    return out


# ──────────────────────────────────────────────
# Temporal parsing
# ──────────────────────────────────────────────

def parse_time(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    parts = out["timestamp"].astype(str).str.split(":", expand=True)
    out["hour"] = pd.to_numeric(parts[0], errors="coerce").fillna(0).astype(int)
    out["minute"] = pd.to_numeric(parts[1], errors="coerce").fillna(0).astype(int)
    out["minute_of_day"] = out["hour"] * 60 + out["minute"]
    # cyclic encoding avoids ordinal cliff between 23:45 and 0:00
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["min_sin"] = np.sin(2 * np.pi * out["minute_of_day"] / 1440)
    out["min_cos"] = np.cos(2 * np.pi * out["minute_of_day"] / 1440)
    out["is_peak"] = out["hour"].between(8, 14).astype(int)
    out["is_evening_rush"] = out["hour"].between(17, 20).astype(int)
    out["is_night"] = ((out["hour"] >= 22) | (out["hour"] <= 5)).astype(int)
    return out


# ──────────────────────────────────────────────
# Lag features  (key: same cell, same slot, previous day)
# ──────────────────────────────────────────────

def add_lag_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Lag features derived from day-48 data:
      lag1_demand          — raw day-48 demand at same (geohash, timestamp)
      lag1_demand_adjusted — lag scaled by per-cell day-49/day-48 night ratio
                             (step A: corrects the day-level shift toward test)
      lag1_demand_relative — lag / cell_mean
                             (step B: pattern signal stripped of absolute level)
    """
    day48 = train[train["day"] == 48][["geohash", "timestamp", "demand"]].copy()
    day48_ts = day48.groupby(["geohash", "timestamp"])["demand"].mean().reset_index()
    day48_ts = day48_ts.rename(columns={"demand": "lag1_demand"})

    # ── Step A: per-cell day-shift ratio ────────────────────────────────────
    # Night timestamps that exist in BOTH day-48 and day-49 (the first few hours)
    night_ts = set(train[train["day"] == 49]["timestamp"].unique())
    d48_night = (
        train[(train["day"] == 48) & (train["timestamp"].isin(night_ts))]
        .groupby("geohash")["demand"].mean()
        .rename("d48_night_mean")
    )
    d49_night = (
        train[train["day"] == 49]
        .groupby("geohash")["demand"].mean()
        .rename("d49_night_mean")
    )
    ratio_df = pd.concat([d48_night, d49_night], axis=1).reset_index()
    ratio_df["cell_day_ratio"] = np.where(
        ratio_df["d48_night_mean"] > 0,
        ratio_df["d49_night_mean"] / ratio_df["d48_night_mean"],
        1.0,
    )
    global_ratio = ratio_df["cell_day_ratio"].median()
    ratio_df["cell_day_ratio"] = ratio_df["cell_day_ratio"].clip(0.3, 5.0)

    # ── Step B: per-cell overall mean (for relative lag) ────────────────────
    cell_mean = (
        train.groupby("geohash")["demand"].mean()
        .rename("geo_cell_mean")
        .reset_index()
    )

    # ── Assemble lag lookup table ────────────────────────────────────────────
    lag_lookup = day48_ts.merge(ratio_df[["geohash", "cell_day_ratio"]], on="geohash", how="left")
    lag_lookup["cell_day_ratio"] = lag_lookup["cell_day_ratio"].fillna(global_ratio)
    lag_lookup = lag_lookup.merge(cell_mean, on="geohash", how="left")
    lag_lookup["geo_cell_mean"] = lag_lookup["geo_cell_mean"].fillna(lag_lookup["lag1_demand"])

    lag_lookup["lag1_demand_adjusted"] = lag_lookup["lag1_demand"] * lag_lookup["cell_day_ratio"]
    lag_lookup["lag1_demand_relative"] = np.where(
        lag_lookup["geo_cell_mean"] > 0,
        lag_lookup["lag1_demand"] / lag_lookup["geo_cell_mean"],
        1.0,
    )

    lag_cols = ["geohash", "timestamp", "lag1_demand", "lag1_demand_adjusted", "lag1_demand_relative"]
    lag_lookup = lag_lookup[lag_cols]

    # ── Attach to day-49 train rows ─────────────────────────────────────────
    train49 = train[train["day"] == 49].copy()
    train49 = train49.merge(lag_lookup, on=["geohash", "timestamp"], how="left")

    # day-48 rows: lag = cell mean, ratio = 1 (no prior day available)
    train48 = train[train["day"] == 48].copy()
    train48 = train48.merge(cell_mean, on="geohash", how="left")
    train48["lag1_demand"] = train48["geo_cell_mean"]
    train48["lag1_demand_adjusted"] = train48["geo_cell_mean"]
    train48["lag1_demand_relative"] = 1.0
    train48 = train48.drop(columns=["geo_cell_mean"])

    train_out = pd.concat([train48, train49], ignore_index=True)

    # ── Attach to test ───────────────────────────────────────────────────────
    test_out = test.copy()
    test_out = test_out.merge(lag_lookup, on=["geohash", "timestamp"], how="left")

    # fallback for any missing lags
    global_lag = train["demand"].mean()
    for col in ["lag1_demand", "lag1_demand_adjusted"]:
        train_out[col] = train_out[col].fillna(global_lag)
        test_out[col] = test_out[col].fillna(global_lag)
    train_out["lag1_demand_relative"] = train_out["lag1_demand_relative"].fillna(1.0)
    test_out["lag1_demand_relative"] = test_out["lag1_demand_relative"].fillna(1.0)

    return train_out, test_out


# ──────────────────────────────────────────────
# Geohash stats (target encoding)
# ──────────────────────────────────────────────

def add_geohash_features(
    df: pd.DataFrame,
    geo_stats: dict[str, pd.DataFrame] | None = None,
    *,
    fit: bool = False,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame] | None]:
    out = df.copy()
    out["geohash_prefix3"] = out["geohash"].str[:3]
    out["geohash_prefix4"] = out["geohash"].str[:4]
    out["geohash_prefix5"] = out["geohash"].str[:5]

    if fit:
        geo_stats = {}
        global_mean = out["demand"].mean()
        # per-cell stats (smooth toward global mean with weight 5)
        cell = (
            out.groupby("geohash")["demand"]
            .agg(geo_mean="mean", geo_count="count", geo_std="std", geo_max="max")
            .reset_index()
        )
        cell["geo_std"] = cell["geo_std"].fillna(0)
        n, m, k = cell["geo_count"], cell["geo_mean"], 5
        cell["geo_smooth_mean"] = (n * m + k * global_mean) / (n + k)
        geo_stats["cell"] = cell

        # prefix-level stats
        for plen in [3, 4, 5]:
            col = f"geohash_prefix{plen}"
            pstats = (
                out.groupby(col)["demand"]
                .agg(**{f"p{plen}_mean": "mean", f"p{plen}_std": "std"})
                .reset_index()
            )
            pstats[f"p{plen}_std"] = pstats[f"p{plen}_std"].fillna(0)
            geo_stats[f"p{plen}"] = pstats

        # hour × cell interaction (avg demand per cell per hour)
        if "hour" in out.columns:
            hour_cell = (
                out.groupby(["geohash", "hour"])["demand"]
                .mean()
                .reset_index()
                .rename(columns={"demand": "geo_hour_mean"})
            )
            geo_stats["hour_cell"] = hour_cell

            # prefix4 × hour (fallback for cells with sparse history)
            p4_hour = (
                out.groupby(["geohash_prefix4", "hour"])["demand"]
                .mean()
                .reset_index()
                .rename(columns={"demand": "p4_hour_mean"})
            )
            geo_stats["p4_hour"] = p4_hour

        # exact 15-min slot × cell (finest spatiotemporal signal)
        ts_cell = (
            out.groupby(["geohash", "timestamp"])["demand"]
            .mean()
            .reset_index()
            .rename(columns={"demand": "geo_ts_mean"})
        )
        geo_stats["ts_cell"] = ts_cell

    assert geo_stats is not None

    # merge cell stats
    cell_stats = geo_stats["cell"]
    out = out.merge(cell_stats, on="geohash", how="left")
    gm = cell_stats["geo_mean"].mean()
    for c in ["geo_mean", "geo_count", "geo_std", "geo_max", "geo_smooth_mean"]:
        out[c] = out[c].fillna(gm if "mean" in c or "max" in c or "smooth" in c else 0)

    # prefix stats
    for plen in [3, 4, 5]:
        col = f"geohash_prefix{plen}"
        pstats = geo_stats[f"p{plen}"]
        out = out.merge(pstats, on=col, how="left")
        for pc in pstats.columns[1:]:
            out[pc] = out[pc].fillna(out[pc].mean())

    # hour × cell
    if "hour" in out.columns and "hour_cell" in geo_stats:
        hc = geo_stats["hour_cell"]
        out = out.merge(hc, on=["geohash", "hour"], how="left")
        out["geo_hour_mean"] = out["geo_hour_mean"].fillna(out["geo_mean"])

    # prefix4 × hour fallback
    if "hour" in out.columns and "p4_hour" in geo_stats:
        out = out.merge(geo_stats["p4_hour"], on=["geohash_prefix4", "hour"], how="left")
        out["p4_hour_mean"] = out["p4_hour_mean"].fillna(out["geo_mean"])
        # for cells we've never seen at this hour, back off to prefix4×hour
        out["geo_hour_mean"] = out["geo_hour_mean"].fillna(out["p4_hour_mean"])

    # exact slot × cell
    if "ts_cell" in geo_stats:
        out = out.merge(geo_stats["ts_cell"], on=["geohash", "timestamp"], how="left")
        # back off: exact slot -> hour mean -> cell mean
        out["geo_ts_mean"] = out["geo_ts_mean"].fillna(
            out.get("geo_hour_mean", out["geo_mean"])
        )

    return out, geo_stats


# ──────────────────────────────────────────────
# Categorical encoding
# ──────────────────────────────────────────────

def encode_categoricals(
    df: pd.DataFrame,
    cat_maps: dict[str, dict] | None = None,
    *,
    fit: bool = False,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    out = df.copy()
    cat_cols = ["RoadType", "LargeVehicles", "Landmarks", "Weather"]
    if fit:
        cat_maps = {}
        for col in cat_cols:
            vals = out[col].fillna("__MISSING__").astype(str)
            cats = sorted(vals.unique())
            cat_maps[col] = {v: i for i, v in enumerate(cats)}

    assert cat_maps is not None
    for col in cat_cols:
        vals = out[col].fillna("__MISSING__").astype(str)
        mapping = cat_maps[col]
        unknown = len(mapping)
        out[f"{col}_enc"] = vals.map(mapping).fillna(unknown).astype(int)

    # useful interactions
    out["lane_x_road"] = out["NumberofLanes"] * out["RoadType_enc"]
    out["large_x_lane"] = (out["LargeVehicles_enc"]) * out["NumberofLanes"]

    return out, cat_maps


# ──────────────────────────────────────────────
# Master pipeline
# ──────────────────────────────────────────────

FEATURE_COLS = [
    "hour", "minute", "minute_of_day",
    "hour_sin", "hour_cos", "min_sin", "min_cos",
    "is_peak", "is_evening_rush", "is_night",
    "day",
    "NumberofLanes", "Temperature",
    "RoadType_enc", "LargeVehicles_enc", "Landmarks_enc", "Weather_enc",
    "lane_x_road", "large_x_lane",
    "lag1_demand", "lag1_demand_adjusted", "lag1_demand_relative",
    "geo_mean", "geo_count", "geo_std", "geo_max", "geo_smooth_mean",
    "p3_mean", "p3_std",
    "p4_mean", "p4_std",
    "p5_mean", "p5_std",
    "geo_hour_mean",
]


def build_feature_matrix(
    train: pd.DataFrame,
    test: pd.DataFrame | None = None,
    *,
    geo_stats: dict | None = None,
    cat_maps: dict | None = None,
    fit: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame | None, list[str], dict | None, dict | None]:
    """
    Returns (train_fe, test_fe, feature_cols, geo_stats, cat_maps).
    Pass test=None if you only need train features (e.g. for CV).
    """
    # numeric coercion up front
    for df in ([train] if test is None else [train, test]):
        df["NumberofLanes"] = pd.to_numeric(df["NumberofLanes"], errors="coerce")
        df["Temperature"] = pd.to_numeric(df["Temperature"], errors="coerce")
        df["day"] = pd.to_numeric(df["day"], errors="coerce")

    # lag features  (needs both train + test together)
    if test is not None:
        train_lag, test_lag = add_lag_features(train, test)
    else:
        # for pure-train CV, build lag from day 48 within train only
        train_lag, _ = add_lag_features(train, train[train["day"] == 49].copy())
        test_lag = None

    tr = add_latlon(parse_time(train_lag))
    te = add_latlon(parse_time(test_lag)) if test_lag is not None else None

    tr, geo_stats = add_geohash_features(tr, geo_stats, fit=fit)
    if te is not None:
        te, _ = add_geohash_features(te, geo_stats, fit=False)

    tr, cat_maps = encode_categoricals(tr, cat_maps, fit=fit)
    if te is not None:
        te, _ = encode_categoricals(te, cat_maps, fit=False)

    # fill numerics with median from train
    num_cols = ["NumberofLanes", "Temperature"]
    for col in num_cols:
        med = tr[col].median()
        tr[col] = tr[col].fillna(med)
        if te is not None:
            te[col] = te[col].fillna(med)

    # only keep features that exist in the dataframe
    feats = [c for c in FEATURE_COLS if c in tr.columns]

    return tr, te, feats, geo_stats, cat_maps
