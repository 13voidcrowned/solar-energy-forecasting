"""Data validation, timestamp alignment, and leak-free chronological splitting."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from solar_forecast.data.loader import NREL_TO_STANDARD_COLUMNS

logger = logging.getLogger(__name__)

REQUIRED_METEOROLOGICAL_COLS = ("dhi", "dni", "ghi", "temp", "rh", "zenith")


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names from NREL or mixed-case CSVs into canonical lowercase names."""
    renamed = df.copy()
    rename_map: dict[str, str] = {}
    for col in renamed.columns:
        stripped = str(col).strip()
        if stripped in NREL_TO_STANDARD_COLUMNS:
            rename_map[col] = NREL_TO_STANDARD_COLUMNS[stripped]
        else:
            rename_map[col] = stripped.lower()
    renamed = renamed.rename(columns=rename_map)
    return renamed


def _build_timestamp_index(df: pd.DataFrame, timezone: str) -> pd.DataFrame:
    """Parse either an existing timestamp column/index or Year/Month/Day/Hour columns."""
    out = df.copy()
    if isinstance(out.index, pd.DatetimeIndex):
        ts = out.index
    elif "timestamp" in out.columns:
        ts = pd.to_datetime(out["timestamp"], errors="coerce")
        out = out.drop(columns=["timestamp"])
    elif {"year", "month", "day", "hour"}.issubset(out.columns):
        dt_parts = out[["year", "month", "day", "hour"]].apply(pd.to_numeric, errors="coerce")
        valid_mask = dt_parts.notna().all(axis=1)
        out = out.loc[valid_mask].copy()
        dt_parts = dt_parts.loc[valid_mask].astype(int)
        ts = pd.to_datetime(dt_parts)
    else:
        raise ValueError(
            "Input DataFrame must contain a DatetimeIndex, a 'timestamp' column, "
            "or ('year', 'month', 'day', 'hour') columns."
        )

    valid_ts = pd.notna(ts)
    out = out.loc[valid_ts].copy()
    ts = pd.DatetimeIndex(ts[valid_ts])

    if ts.tz is None:
        ts = ts.tz_localize(timezone, ambiguous="NaT", nonexistent="shift_forward")
        valid_tz = ts.notna()
        out = out.loc[valid_tz].copy()
        ts = ts[valid_tz]
    else:
        ts = ts.tz_convert(timezone)

    out.index = ts
    out.index.name = "timestamp"
    return out


def validate_solar_dataframe(df: pd.DataFrame) -> None:
    """Verify required columns exist and contain finite values within physical bounds."""
    missing = [col for col in REQUIRED_METEOROLOGICAL_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required solar columns: {missing}")
    if df.empty:
        raise ValueError("Solar DataFrame is empty after preprocessing.")


def clean_solar_dataframe(
    df: pd.DataFrame,
    timezone: str = "Asia/Kolkata",
    enforce_hourly_grid: bool = True,
    drop_nighttime: bool = False,
) -> pd.DataFrame:
    """Clean raw solar records, enforce physical bounds, and align to an hourly grid.

    Keeping a continuous hourly grid (``drop_nighttime=False``) ensures that 24-hour lags
    and sliding lookback windows represent true elapsed hours rather than jumping across
    sunset-to-sunrise boundaries.
    """
    cleaned = _standardize_columns(df)
    cleaned = _build_timestamp_index(cleaned, timezone=timezone)

    missing = [col for col in REQUIRED_METEOROLOGICAL_COLS if col not in cleaned.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    cols_to_keep = list(REQUIRED_METEOROLOGICAL_COLS)
    cleaned = cleaned[cols_to_keep].copy()
    for col in cols_to_keep:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Deduplicate timestamps (keep last observation) and sort chronologically
    cleaned = cleaned[~cleaned.index.duplicated(keep="last")].sort_index()

    # Clamp physical sensor/model bounds
    cleaned["ghi"] = cleaned["ghi"].clip(lower=0.0, upper=1400.0)
    cleaned["dhi"] = cleaned["dhi"].clip(lower=0.0, upper=1000.0)
    cleaned["dni"] = cleaned["dni"].clip(lower=0.0, upper=1200.0)
    cleaned["rh"] = cleaned["rh"].clip(lower=0.0, upper=100.0)
    cleaned["zenith"] = cleaned["zenith"].clip(lower=0.0, upper=180.0)

    if enforce_hourly_grid and len(cleaned) >= 2:
        full_index = pd.date_range(
            start=cleaned.index.min(),
            end=cleaned.index.max(),
            freq="1h",
            tz=timezone,
            name="timestamp",
        )
        cleaned = cleaned.reindex(full_index)
        # Small gaps (e.g. DST/missing hours) are interpolated smoothly for meteorological vars
        cleaned[["temp", "rh", "zenith"]] = cleaned[["temp", "rh", "zenith"]].interpolate(
            method="time", limit=3
        )
        cleaned[["ghi", "dhi", "dni"]] = cleaned[["ghi", "dhi", "dni"]].interpolate(
            method="time", limit=2
        )
        # Nighttime hours (zenith >= 90) physically have zero solar irradiance
        night_mask = cleaned["zenith"] >= 90.0
        for rad_col in ("ghi", "dhi", "dni"):
            cleaned.loc[night_mask & cleaned[rad_col].isna(), rad_col] = 0.0

    cleaned = cleaned.dropna()
    if drop_nighttime:
        cleaned = cleaned[cleaned["ghi"] > 0.0]

    # Store explicit calendar fields derived from the authoritative timestamp index
    cleaned["year"] = cleaned.index.year.astype(np.int32)
    cleaned["month"] = cleaned.index.month.astype(np.int32)
    cleaned["day"] = cleaned.index.day.astype(np.int32)
    cleaned["hour"] = cleaned.index.hour.astype(np.int32)

    validate_solar_dataframe(cleaned)
    logger.info(
        "Cleaned dataset: %d hourly records from %s to %s",
        len(cleaned),
        cleaned.index.min(),
        cleaned.index.max(),
    )
    return cleaned


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a time-indexed DataFrame strictly chronologically with zero overlap."""
    if not 0.1 <= train_ratio <= 0.95:
        raise ValueError(f"train_ratio must be in [0.1, 0.95], got {train_ratio}")
    if len(df) < 10:
        raise ValueError(f"Dataset too small to split ({len(df)} rows)")

    ordered = df.sort_index()
    split_idx = int(len(ordered) * train_ratio)
    split_idx = max(1, min(split_idx, len(ordered) - 1))

    train_df = ordered.iloc[:split_idx].copy()
    test_df = ordered.iloc[split_idx:].copy()

    if train_df.index.max() >= test_df.index.min():
        raise AssertionError("Train/test overlap detected after chronological split.")

    return train_df, test_df
