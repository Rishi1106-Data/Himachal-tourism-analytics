"""
data_preprocessing.py
======================
Loading, schema validation, data-quality profiling, and cleaning for the
Himachal Pradesh tourist-vehicle movement dataset.

Typical usage
-------------
    from src.data_preprocessing import load_dataset, validate_dataset, clean_data

    df_raw   = load_dataset()
    _        = validate_dataset(df_raw)
    df_clean = clean_data(df_raw)
"""

from __future__ import annotations

import glob
import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import config

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# 1. Loading
# --------------------------------------------------------------------------
def locate_dataset(default_path: Optional[Path] = None) -> Path:
    """Resolve a path to the movement CSV.

    Checks the canonical project location first (``data/raw/``), then
    falls back to a recursive glob so the pipeline still works if the
    file was placed elsewhere in the working tree.
    """
    default_path = default_path or config.RAW_DATA_PATH
    if default_path.exists():
        return default_path

    hits = sorted(glob.glob("**/*imachal*ourism*.csv", recursive=True))
    if hits:
        logger.warning("Falling back to discovered file: %s", hits[0])
        return Path(hits[0])

    raise FileNotFoundError(
        "Could not locate the Himachal tourism CSV. Place it at "
        f"'{default_path}' or pass an explicit path to load_dataset()."
    )


def load_dataset(path: Optional[Path] = None) -> pd.DataFrame:
    """Read the raw movement records into a DataFrame with parsed timestamps."""
    path = locate_dataset(path)
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    logger.info("Loaded %s | shape=%s", path, df.shape)
    return df


# --------------------------------------------------------------------------
# 2. Validation
# --------------------------------------------------------------------------
def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Check schema completeness and that numeric fields lie within
    physically plausible ranges. Returns a range-check report DataFrame.
    """
    missing = [c for c in config.EXPECTED_SCHEMA if c not in df.columns]
    extra = [c for c in df.columns if c not in config.EXPECTED_SCHEMA]
    if missing:
        logger.warning("Missing expected columns: %s", missing)
    if extra:
        logger.info("Unexpected extra columns: %s", extra)

    rows = []
    for col, (lo, hi) in config.PLAUSIBLE_RANGES.items():
        if col in df.columns:
            out = int(((df[col] < lo) | (df[col] > hi)).sum())
            rows.append({
                "column": col,
                "min": round(float(df[col].min()), 3),
                "max": round(float(df[col].max()), 3),
                "allowed": f"[{lo}, {hi}]",
                "out_of_range": out,
            })
    report = pd.DataFrame(rows)

    n_bad_ts = int(df["timestamp"].isna().sum())
    logger.info(
        "Time span: %s to %s | invalid timestamps: %d",
        df["timestamp"].min(), df["timestamp"].max(), n_bad_ts,
    )
    return report


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return a table of columns with missing values, sorted descending."""
    miss = df.isnull().sum()
    pct = (miss / len(df) * 100).round(3)
    rep = (
        pd.DataFrame({"missing": miss, "percent": pct})
        .query("missing > 0")
        .sort_values("missing", ascending=False)
    )
    return rep


def duplicate_report(df: pd.DataFrame) -> tuple[int, Optional[int]]:
    """Count exact full-row duplicates and duplicates on the natural key
    (vehicle_id, timestamp).
    """
    full = int(df.duplicated().sum())
    key = ["vehicle_id", "timestamp"]
    key_dupes = int(df.duplicated(subset=key).sum()) if all(k in df for k in key) else None
    return full, key_dupes


def iqr_bounds(series: pd.Series) -> tuple[float, float]:
    """Return the (lower, upper) Tukey fence for a numeric series."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def outlier_report(df: pd.DataFrame, fields: list[str] = config.NUMERIC_FIELDS) -> pd.DataFrame:
    """Summarise IQR-rule outlier counts for each numeric field."""
    rows = []
    for c in fields:
        lo, hi = iqr_bounds(df[c])
        n = int(((df[c] < lo) | (df[c] > hi)).sum())
        rows.append({
            "field": c, "lower": round(lo, 2), "upper": round(hi, 2),
            "outliers": n, "pct": round(100 * n / len(df), 2),
        })
    return pd.DataFrame(rows).sort_values("outliers", ascending=False)


# --------------------------------------------------------------------------
# 3. Cleaning
# --------------------------------------------------------------------------
def standardise_district(s: pd.Series) -> pd.Series:
    """Normalise free-text district spellings to a canonical label set."""
    s = s.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    return s.str.lower().map(config.DISTRICT_CANON).fillna(s.str.title())


def winsorise(series: pd.Series) -> tuple[pd.Series, int]:
    """Clip a series to its IQR fences; returns (clipped series, n capped)."""
    lo, hi = iqr_bounds(series)
    return series.clip(lo, hi), int(((series < lo) | (series > hi)).sum())


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Produce a single, analysis-ready trip-level table.

    Steps: drop exact duplicates and unparseable timestamps, impute
    residual nulls (median for numeric, mode for categorical), derive
    calendar features, standardise district names, and winsorise
    speed / congestion to their IQR fences.
    """
    df = df.copy()
    before = len(df)
    df = df.drop_duplicates()
    logger.info("Removed %d duplicate rows.", before - len(df))

    bad_ts = int(df["timestamp"].isna().sum())
    df = df.dropna(subset=["timestamp"])
    logger.info("Dropped %d rows with invalid timestamps.", bad_ts)

    for c in config.NUMERIC_COLS:
        if c in df and df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())
    for c in config.CATEG_COLS:
        if c in df and df[c].isna().any():
            df[c] = df[c].fillna(df[c].mode().iloc[0])

    df["year"] = df["timestamp"].dt.year
    if "month" not in df:
        df["month"] = df["timestamp"].dt.month
    if "weekend_flag" not in df:
        df["weekend_flag"] = (df["timestamp"].dt.dayofweek >= 5).astype(int)
    df[["year", "month", "weekend_flag"]] = df[["year", "month", "weekend_flag"]].astype(int)

    df["district"] = standardise_district(df["district"])

    capped_total = 0
    for c in ["speed_kmph", "congestion_index"]:
        df[c], capped = winsorise(df[c])
        capped_total += capped
    logger.info("Winsorised %d extreme speed/congestion values to IQR fences.", capped_total)

    return df.reset_index(drop=True)


if __name__ == "__main__":
    raw = load_dataset()
    validate_dataset(raw)
    cleaned = clean_data(raw)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.PROCESSED_DIR / "cleaned_dataset.csv"
    cleaned.to_csv(out_path, index=False)
    logger.info("Wrote cleaned dataset to %s", out_path)
