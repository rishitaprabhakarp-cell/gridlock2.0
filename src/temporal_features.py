"""Temporal feature engineering: lags, rolling stats, cyclical time, cross-day lag."""

from __future__ import annotations

import numpy as np
import pandas as pd

SLOT_MINUTES = 15
CAT_COLS = ["geohash", "RoadType", "LargeVehicles", "Landmarks", "Weather"]
NUM_COLS = [
    "hour", "minute", "tmin", "hour_sin", "hour_cos", "slot_sin", "slot_cos",
    "NumberofLanes", "Temperature",
    "lag_1", "lag_2", "lag_3", "roll_mean_3", "roll_std_3",
    "d48_same_slot", "d49_last_known", "geo_hour_mean",
]
DROP_COLS = {
    "Index", "demand", "timestamp", "geo4", "geo_hour_key",
}


def parse_tmin(ts: str) -> int:
    try:
        h, m = map(int, str(ts).split(":"))
        return h * 60 + m
    except Exception:
        return 0


def _add_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    parts = out["timestamp"].astype(str).str.split(":", expand=True)
    out["hour"] = pd.to_numeric(parts[0], errors="coerce").fillna(0).astype(int)
    out["minute"] = pd.to_numeric(parts[1], errors="coerce").fillna(0).astype(int)
    out["tmin"] = out["hour"] * 60 + out["minute"]
    out["time_slot"] = (out["tmin"] // SLOT_MINUTES).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["slot_sin"] = np.sin(2 * np.pi * out["time_slot"] / 96)
    out["slot_cos"] = np.cos(2 * np.pi * out["time_slot"] / 96)
    return out


def _intraday_lookup(history: pd.DataFrame) -> pd.DataFrame:
    """One row per (geohash, day, tmin) with mean demand."""
    return (
        history.groupby(["geohash", "day", "tmin"], as_index=False)["demand"]
        .mean()
        .rename(columns={"demand": "demand_at_tmin"})
    )


def _attach_intraday_lags(
    df: pd.DataFrame,
    lookup: pd.DataFrame,
    global_mean: float,
) -> pd.DataFrame:
    out = df.copy()
    for k in (1, 2, 3):
        keys = out[["geohash", "day", "tmin"]].copy()
        keys["tmin"] = keys["tmin"] - SLOT_MINUTES * k
        merged = keys.merge(
            lookup,
            on=["geohash", "day", "tmin"],
            how="left",
        )
        out[f"lag_{k}"] = merged["demand_at_tmin"].astype(float)

    lag_mat = out[["lag_1", "lag_2", "lag_3"]]
    out["roll_mean_3"] = lag_mat.mean(axis=1, skipna=True)
    out["roll_std_3"] = lag_mat.std(axis=1, skipna=True).fillna(0)

    for col in ["lag_1", "lag_2", "lag_3", "roll_mean_3"]:
        out[col] = out[col].fillna(global_mean)
    return out


def _cross_day_and_geo(
    df: pd.DataFrame,
    train: pd.DataFrame,
    global_mean: float,
) -> pd.DataFrame:
    out = df.copy()
    tr_ref = _add_time_columns(train) if "tmin" not in train.columns else train.copy()
    d48 = tr_ref[tr_ref["day"] == tr_ref["day"].min()]
    d49 = tr_ref[tr_ref["day"] == tr_ref["day"].max()]

    d48_slot = d48.groupby(["geohash", "timestamp"])["demand"].mean()
    out["d48_same_slot"] = out.set_index(["geohash", "timestamp"]).index.map(d48_slot)
    out["d48_same_slot"] = out["d48_same_slot"].astype(float)

    d49_hist = (
        d49.sort_values("tmin")
        .groupby("geohash")["demand"]
        .last()
    )
    out["d49_last_known"] = out["geohash"].map(d49_hist).astype(float)

    d48_geo_hour = d48.groupby(["geohash", "hour"])["demand"].mean()
    out["geo_hour_mean"] = out.set_index(["geohash", "hour"]).index.map(d48_geo_hour)
    out["geo_hour_mean"] = out["geo_hour_mean"].astype(float)

    out["d48_same_slot"] = out["d48_same_slot"].fillna(out["geo_hour_mean"]).fillna(global_mean)
    out["d49_last_known"] = out["d49_last_known"].fillna(out["d48_same_slot"])
    out["geo_hour_mean"] = out["geo_hour_mean"].fillna(global_mean)

    for k in (1, 2, 3):
        out[f"lag_{k}"] = out[f"lag_{k}"].fillna(out["d49_last_known"]).fillna(out["d48_same_slot"])
    out["roll_mean_3"] = out["roll_mean_3"].fillna(out["d49_last_known"])
    return out


def _smooth_te(series_key: pd.Series, y: pd.Series, smoothing: float, global_mean: float) -> dict:
    tmp = pd.DataFrame({"key": series_key.astype(str), "y": y})
    s = tmp.groupby("key")["y"].agg(["mean", "count"])
    return ((s["mean"] * s["count"] + global_mean * smoothing) / (s["count"] + smoothing)).to_dict()


def _add_target_encoding(
    tr: pd.DataFrame,
    te: pd.DataFrame | None,
    te_source: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Target encodings fit on te_source only (train fold) to avoid leakage."""
    global_mean = float(te_source["demand"].mean())
    tr = tr.copy()
    tr["geo4"] = tr["geohash"].str[:4]
    tr["geo_hour_key"] = tr["geohash"] + "_" + tr["hour"].astype(str)

    encoders = {
        "geohash_te": _smooth_te(te_source["geohash"], te_source["demand"], 30, global_mean),
        "geo4_te": _smooth_te(te_source["geohash"].str[:4], te_source["demand"], 50, global_mean),
        "geo_hour_te": _smooth_te(
            te_source["geohash"] + "_" + te_source["hour"].astype(str),
            te_source["demand"],
            10,
            global_mean,
        ),
    }

    for name, mapping in encoders.items():
        key_col = {"geohash_te": "geohash", "geo4_te": "geo4", "geo_hour_te": "geo_hour_key"}[name]
        tr[name] = tr[key_col].astype(str).map(mapping).fillna(global_mean)

    if te is None:
        return tr, None

    te = te.copy()
    te["geo4"] = te["geohash"].str[:4]
    te["geo_hour_key"] = te["geohash"] + "_" + te["hour"].astype(str)
    for name, mapping in encoders.items():
        key_col = {"geohash_te": "geohash", "geo4_te": "geo4", "geo_hour_te": "geo_hour_key"}[name]
        te[name] = te[key_col].astype(str).map(mapping).fillna(global_mean)
    return tr, te


def _prep_cats(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["NumberofLanes"] = pd.to_numeric(out["NumberofLanes"], errors="coerce").fillna(-1)
    out["Temperature"] = pd.to_numeric(out["Temperature"], errors="coerce")
    med = out["Temperature"].median()
    out["Temperature"] = out["Temperature"].fillna(med if pd.notna(med) else -999)
    out["day"] = pd.to_numeric(out["day"], errors="coerce")
    for c in CAT_COLS:
        out[c] = out[c].fillna("NA").astype(str)
    return out


def build_temporal_features(
    train: pd.DataFrame,
    test: pd.DataFrame | None = None,
    *,
    history: pd.DataFrame | None = None,
    te_source: pd.DataFrame | None = None,
    fit_te: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame | None, list[str], list[str]]:
    """
    Build temporal features for train (+ optional test).

    history: rows used for intraday lag lookup (must not include val labels when CV).
    te_source: rows used to fit target encodings (train fold only when CV).
    """
    global_mean = float(train["demand"].mean()) if "demand" in train.columns else 0.09
    hist = history if history is not None else train

    tr = _prep_cats(_add_time_columns(train))
    hist_fe = _prep_cats(_add_time_columns(hist))
    lookup = _intraday_lookup(hist_fe)
    tr = _attach_intraday_lags(tr, lookup, global_mean)
    tr = _cross_day_and_geo(tr, train, global_mean)

    te_out = None
    if test is not None:
        te = _prep_cats(_add_time_columns(test))
        te = _attach_intraday_lags(te, lookup, global_mean)
        te_out = _cross_day_and_geo(te, train, global_mean)

    if fit_te:
        src = te_source if te_source is not None else train
        src = _prep_cats(_add_time_columns(src))
        tr, te_out = _add_target_encoding(tr, te_out, src)
    elif te_out is not None:
        tr, te_out = _add_target_encoding(tr, te_out, train)

    xgb_extra = ["geohash_te", "geo4_te", "geo_hour_te"]
    feature_cols = NUM_COLS + (xgb_extra if fit_te or "geohash_te" in tr.columns else [])
    feature_cols = [c for c in feature_cols if c in tr.columns]

    return tr, te_out, feature_cols, CAT_COLS


def feature_matrix(
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    for_xgb: bool = False,
) -> pd.DataFrame:
    cols = feature_cols.copy()
    if for_xgb:
        cols = [c for c in cols if c not in CAT_COLS]
    return df[cols].reset_index(drop=True)
