#!/usr/bin/env python3
"""
Blend submission_full.csv (XGB + temporal features) and submission_catboost.csv.

Default weights come from temporal OOF in train_temporal.py (typically ~0.5/0.5).
Previous best with fixed 0.6/0.4 was 91.38 before temporal pipeline.

Run after:  python train_temporal.py
Or with legacy files:  python blend_ensemble.py --w-cat 0.6 --w-xgb 0.4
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

import argparse
from pathlib import Path

import pandas as pd

FULL = SUBMISSIONS_DIR / "submission_full.csv"
CAT = SUBMISSIONS_DIR / "submission_catboost.csv"
OUT = SUBMISSIONS_DIR / "submission_ensemble.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w-cat", type=float, default=0.4)
    ap.add_argument("--w-xgb", type=float, default=0.6)
    args = ap.parse_args()

    if not FULL.exists():
        raise FileNotFoundError(f"{FULL} not found — run train_temporal.py first")
    if not CAT.exists():
        raise FileNotFoundError(f"{CAT} not found — run train_temporal.py first")

    w_cat, w_xgb = args.w_cat, args.w_xgb
    s = w_cat + w_xgb
    w_cat, w_xgb = w_cat / s, w_xgb / s

    sub_full = pd.read_csv(FULL)
    sub_cat = pd.read_csv(CAT)
    if not sub_full["Index"].equals(sub_cat["Index"]):
        sub_cat = sub_cat.set_index("Index").reindex(sub_full["Index"]).reset_index()

    out = sub_full.copy()
    out["demand"] = w_cat * sub_cat["demand"] + w_xgb * sub_full["demand"]
    out.to_csv(OUT, index=False)
    print(f"✓ {OUT.name}  weights CatBoost={w_cat:.2f} XGB={w_xgb:.2f}  mean={out['demand'].mean():.4f}")


if __name__ == "__main__":
    main()
