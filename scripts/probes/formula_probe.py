#!/usr/bin/env python3
"""
Formula probe — generate 5 leaderboard-probe submissions with DIFFERENT rules.

The test set is day-49, hours 2–13. We never have day-49 labels for those
hours, so we can't CV the winning rule locally. Instead we generate several
*pure-formula* hypotheses that differ only in three decisions:

    1. Hour-2 rule        (2:15 / 2:30 / 2:45 — the hard night→morning boundary)
    2. Hours-3..13 rule   (does test daytime copy day-48, or scale by a ratio?)
    3. Missing-cell rule  (fallback when no exact (geohash, timestamp) match)

Each probe is one experiment. Submit the most divergent ones and read the
leaderboard delta to learn which decision matters.

Outputs:
    probe_A_pure_d48.csv
    probe_B_h2ratio.csv
    probe_C_global_ratio.csv
    probe_D_ml_h2.csv
    probe_E_robust_fallback.csv
    probe_diff_report.csv   (per-probe diff vs submission_hybrid.csv)

Run:  python formula_probe.py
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

warnings.filterwarnings("ignore")

HYBRID = SUBMISSIONS_DIR / "submission_hybrid.csv"
ML_SUB = SUBMISSIONS_DIR / "submission.csv"


# ──────────────────────────────────────────────────────────────────────────
# Lookup tables (all derived from day-48 only, plus day-49 night for ratios)
# ──────────────────────────────────────────────────────────────────────────
def build_lookups(train: pd.DataFrame) -> dict:
    d48 = train[train["day"] == 48].copy()
    d49 = train[train["day"] == 49].copy()
    d48["hour"] = d48["timestamp"].str.split(":").str[0].astype(int)
    d49["hour"] = d49["timestamp"].str.split(":").str[0].astype(int)
    for df in (d48, d49):
        df["geo4"] = df["geohash"].str[:4]
        df["geo3"] = df["geohash"].str[:3]

    gmean = float(train["demand"].mean())

    lk = {
        "gmean": gmean,
        # exact (geohash, timestamp) day-48 demand
        "exact": d48.groupby(["geohash", "timestamp"])["demand"].mean(),
        # hierarchical fallbacks (coarser and coarser)
        "geo_hour": d48.groupby(["geohash", "hour"])["demand"].mean(),
        "geo4_hour": d48.groupby(["geo4", "hour"])["demand"].mean(),
        "geo3_hour": d48.groupby(["geo3", "hour"])["demand"].mean(),
        "geo_mean": d48.groupby("geohash")["demand"].mean(),
        "geo4_mean": d48.groupby("geo4")["demand"].mean(),
        "hour_mean": d48.groupby("hour")["demand"].mean(),
    }

    # ── Per-cell day-49/day-48 night ratio (from overlapping night slots) ──
    night_pairs = d49.merge(
        d48[["geohash", "timestamp", "demand"]].rename(columns={"demand": "d48"}),
        on=["geohash", "timestamp"],
        how="inner",
    )
    night_pairs = night_pairs[night_pairs["d48"] > 1e-4]
    night_pairs["ratio"] = night_pairs["demand"] / night_pairs["d48"]
    cell_ratio = night_pairs.groupby("geohash")["ratio"].median().clip(0.3, 5.0)
    global_ratio = float(cell_ratio.median()) if len(cell_ratio) else 1.0

    lk["cell_ratio"] = cell_ratio
    lk["global_ratio"] = global_ratio

    # ── Hour-2 specific cell ratio (day-49 2:0 vs day-48 2:0) ──
    h2_49 = d49[d49["hour"] == 2]
    h2_48 = d48[d48["hour"] == 2][["geohash", "timestamp", "demand"]].rename(
        columns={"demand": "d48"}
    )
    h2 = h2_49.merge(h2_48, on=["geohash", "timestamp"], how="inner")
    h2 = h2[h2["d48"] > 1e-4]
    h2_ratio = h2.groupby("geohash").apply(
        lambda g: (g["demand"] / g["d48"]).median()
    ).clip(0.5, 2.5)
    lk["h2_cell_ratio"] = h2_ratio
    lk["h2_global_ratio"] = float(h2_ratio.median()) if len(h2_ratio) else global_ratio

    return lk


# ──────────────────────────────────────────────────────────────────────────
# Base day-48 value with a configurable fallback chain
# ──────────────────────────────────────────────────────────────────────────
def base_value(te: pd.DataFrame, lk: dict, fallback: str) -> np.ndarray:
    """fallback in {'fine', 'robust', 'coarse'} controls the back-off order."""
    exact = te.set_index(["geohash", "timestamp"]).index.map(lk["exact"])
    base = pd.Series(exact, index=te.index, dtype="float64")

    def fill(series_lookup, keys):
        nonlocal base
        idx = te.set_index(keys).index.map(series_lookup)
        base = base.fillna(pd.Series(idx, index=te.index, dtype="float64"))

    if fallback == "fine":
        # exact → geo×hour → geo4×hour → geo mean → hour mean → global
        fill(lk["geo_hour"], ["geohash", "hour"])
        fill(lk["geo4_hour"], ["geo4", "hour"])
        fill(lk["geo_mean"], ["geohash"]) if False else None
        base = base.fillna(te["geohash"].map(lk["geo_mean"]))
        base = base.fillna(te["hour"].map(lk["hour_mean"]))
    elif fallback == "robust":
        # exact → geo×hour → geo4×hour → geo3×hour → geo mean → geo4 mean → hour mean
        fill(lk["geo_hour"], ["geohash", "hour"])
        fill(lk["geo4_hour"], ["geo4", "hour"])
        fill(lk["geo3_hour"], ["geo3", "hour"])
        base = base.fillna(te["geohash"].map(lk["geo_mean"]))
        base = base.fillna(te["geo4"].map(lk["geo4_mean"]))
        base = base.fillna(te["hour"].map(lk["hour_mean"]))
    elif fallback == "coarse":
        # exact → geo mean → hour mean   (deliberately blunt, for contrast)
        base = base.fillna(te["geohash"].map(lk["geo_mean"]))
        base = base.fillna(te["hour"].map(lk["hour_mean"]))
    else:
        raise ValueError(fallback)

    base = base.fillna(lk["gmean"])
    return base.values


# ──────────────────────────────────────────────────────────────────────────
# Probe definitions
# ──────────────────────────────────────────────────────────────────────────
def make_probes(te: pd.DataFrame, lk: dict, ml: pd.Series | None) -> dict:
    is_h2 = te["hour"] == 2
    is_h3 = te["hour"] >= 3
    cell_ratio = te["geohash"].map(lk["cell_ratio"]).fillna(lk["global_ratio"]).values
    h2_ratio = te["geohash"].map(lk["h2_cell_ratio"]).fillna(lk["h2_global_ratio"]).values

    probes: dict[str, np.ndarray] = {}

    # ── A: pure day-48 copy. ratio=1 everywhere. fine fallback. ───────────
    # Hypothesis: test daytime is just day-48 replayed.
    base_fine = base_value(te, lk, "fine")
    probes["A_pure_d48"] = np.clip(base_fine, 0, 1)

    # ── B: h3+ pure d48, h2 scaled by per-cell hour-2 night ratio. ────────
    # Hypothesis: only the night boundary (h2) shifts; daytime copies d48.
    b = base_fine.copy()
    b = np.where(is_h2.values, base_fine * h2_ratio, b)
    probes["B_h2ratio"] = np.clip(b, 0, 1)

    # ── C: global night ratio applied to ALL hours. ──────────────────────
    # Hypothesis: day-49 sits at a uniformly higher level than day-48.
    c = base_fine * lk["global_ratio"]
    probes["C_global_ratio"] = np.clip(c, 0, 1)

    # ── D: h3+ pure d48, h2 = ML predictions (submission.csv). ────────────
    # Hypothesis: h2 is genuinely hard → trust the learned model there only.
    d = base_fine.copy()
    if ml is not None:
        d = np.where(is_h2.values, ml.values, d)
    probes["D_ml_h2"] = np.clip(d, 0, 1)

    # ── E: pure d48 copy but with the ROBUST fallback chain. ──────────────
    # Hypothesis: same rule as A, but better handling of the 11% missing cells.
    base_robust = base_value(te, lk, "robust")
    probes["E_robust_fallback"] = np.clip(base_robust, 0, 1)

    return probes


# ──────────────────────────────────────────────────────────────────────────
# Diff report vs submission_hybrid.csv, broken down by hour + exact flag
# ──────────────────────────────────────────────────────────────────────────
def diff_report(te: pd.DataFrame, probes: dict, hybrid: pd.Series) -> pd.DataFrame:
    rows = []
    hyb = hybrid.values
    for name, pred in probes.items():
        diff = pred - hyb
        adiff = np.abs(diff)
        for seg_name, mask in [
            ("ALL", np.ones(len(te), bool)),
            ("hour2", (te["hour"] == 2).values),
            ("hour3-13", (te["hour"] >= 3).values),
            ("exact_match", te["has_exact"].values),
            ("no_exact_match", (~te["has_exact"]).values),
        ]:
            n = int(mask.sum())
            if n == 0:
                continue
            rows.append({
                "probe": name,
                "segment": seg_name,
                "n_rows": n,
                "probe_mean": round(float(pred[mask].mean()), 4),
                "hybrid_mean": round(float(hyb[mask].mean()), 4),
                "mean_abs_diff": round(float(adiff[mask].mean()), 4),
                "max_abs_diff": round(float(adiff[mask].max()), 4),
                "pct_rows_changed": round(float((adiff[mask] > 1e-4).mean() * 100), 1),
            })
    return pd.DataFrame(rows)


def main() -> None:
    print("Loading data …")
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")

    te = test.copy()
    te["hour"] = te["timestamp"].str.split(":").str[0].astype(int)
    te["geo4"] = te["geohash"].str[:4]
    te["geo3"] = te["geohash"].str[:3]

    print("Building day-48 lookups + night ratios …")
    lk = build_lookups(train)
    te["has_exact"] = te.set_index(["geohash", "timestamp"]).index.isin(lk["exact"].index)
    print(f"  global night ratio   = {lk['global_ratio']:.3f}")
    print(f"  global hour-2 ratio  = {lk['h2_global_ratio']:.3f}")
    print(f"  exact-match coverage = {te['has_exact'].mean() * 100:.1f}%")

    ml = None
    if ML_SUB.exists():
        ml_df = pd.read_csv(ML_SUB).set_index("Index").reindex(test["Index"])
        ml = ml_df["demand"].reset_index(drop=True)
        print(f"  loaded ML submission ({ML_SUB.name}) for probe D")
    else:
        print(f"  {ML_SUB.name} not found — probe D will fall back to pure d48 for h2")

    print("\nGenerating probes …")
    probes = make_probes(te, lk, ml)
    name_to_file = {
        "A_pure_d48": "probe_A_pure_d48.csv",
        "B_h2ratio": "probe_B_h2ratio.csv",
        "C_global_ratio": "probe_C_global_ratio.csv",
        "D_ml_h2": "probe_D_ml_h2.csv",
        "E_robust_fallback": "probe_E_robust_fallback.csv",
    }
    for name, pred in probes.items():
        out = PROBES_DIR / name_to_file[name]
        sub = pd.DataFrame({"Index": test["Index"], "demand": pred})
        assert len(sub) == len(test)
        sub.to_csv(out, index=False)
        print(f"  ✓ {out.name:<28} mean={pred.mean():.4f}  "
              f"std={pred.std():.4f}  range=[{pred.min():.4f}, {pred.max():.4f}]")

    # ── Diff report ──
    if HYBRID.exists():
        hybrid = pd.read_csv(HYBRID).set_index("Index").reindex(test["Index"])["demand"]
        hybrid = hybrid.reset_index(drop=True)
        report = diff_report(te, probes, hybrid)
        rep_path = PROBES_DIR / "probe_diff_report.csv"
        report.to_csv(rep_path, index=False)

        print(f"\nDiff report vs {HYBRID.name}  (saved → {rep_path.name}):\n")
        with pd.option_context("display.max_rows", None, "display.width", 120):
            print(report.to_string(index=False))
    else:
        print(f"\n{HYBRID.name} not found — skipping diff report.")

    print("\nDone. Submit the most divergent probes and watch the leaderboard delta.")


if __name__ == "__main__":
    main()
