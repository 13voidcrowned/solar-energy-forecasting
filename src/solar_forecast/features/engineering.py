"""Domain-specific solar irradiance feature engineering without target leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from solar_forecast.config import ALL_MODEL_FEATURES, TARGET_COLUMN

SOLAR_CONSTANT_WM2 = 1361.0


def compute_clearness_index(ghi: pd.Series | np.ndarray, zenith_deg: pd.Series | np.ndarray) -> np.ndarray:
    """Compute bounded atmospheric clearness index Kt = GHI / (I0 * cos(zenith)).

    Returns 0.0 when the sun is near or below the horizon (cos(zenith) <= 0.05) to
    prevent division-by-zero blowups at sunrise/sunset.
    """
    ghi_arr = np.asarray(ghi, dtype=float)
    cos_z = np.cos(np.radians(np.asarray(zenith_deg, dtype=float)))
    kt = np.zeros_like(ghi_arr, dtype=float)
    valid = cos_z > 0.05
    kt[valid] = ghi_arr[valid] / (SOLAR_CONSTANT_WM2 * cos_z[valid])
    return np.clip(kt, 0.0, 1.0)


def engineer_features(
    df: pd.DataFrame,
    drop_na: bool = True,
) -> pd.DataFrame:
    """Add cyclical time, lag, rolling, and clearness-index features to cleaned hourly data."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("engineer_features expects a DataFrame indexed by DatetimeIndex.")

    featured = df.sort_index().copy()

    hour = featured.index.hour.to_numpy(dtype=float)
    day_of_year = featured.index.dayofyear.to_numpy(dtype=float)

    # 1. Cyclical calendar encodings
    featured["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    featured["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    featured["day_of_year_sin"] = np.sin(2.0 * np.pi * day_of_year / 365.25)
    featured["day_of_year_cos"] = np.cos(2.0 * np.pi * day_of_year / 365.25)

    # 2. Causal historical GHI lags and rolling averages
    featured["ghi_lag_1h"] = featured["ghi"].shift(1)
    featured["ghi_lag_24h"] = featured["ghi"].shift(24)
    featured["ghi_roll_mean_3h"] = featured["ghi"].rolling(window=3, min_periods=3).mean()
    featured["ghi_roll_mean_24h"] = featured["ghi"].rolling(window=24, min_periods=24).mean()

    # 3. Safe atmospheric clearness index
    featured["clearness_index"] = compute_clearness_index(
        featured["ghi"].to_numpy(), featured["zenith"].to_numpy()
    )

    if drop_na:
        featured = featured.dropna()

    return featured


def build_sequence_dataset(
    df: pd.DataFrame,
    feature_cols: tuple[str, ...] | list[str] = ALL_MODEL_FEATURES,
    target_col: str = TARGET_COLUMN,
    lookback: int = 24,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Create 3D sliding-window sequences (n_samples, lookback, n_features) and targets.

    Sample ``i`` uses features from ``[i, i + lookback)`` to predict target at ``i + lookback``.
    """
    if lookback < 1:
        raise ValueError(f"lookback must be >= 1, got {lookback}")
    if len(df) <= lookback:
        raise ValueError(
            f"Need more than lookback={lookback} rows to build sequences, got {len(df)}"
        )

    feature_values = df[list(feature_cols)].to_numpy(dtype=np.float32)
    target_values = df[target_col].to_numpy(dtype=np.float32)

    n_samples = len(df) - lookback
    n_features = feature_values.shape[1]

    # Build sliding windows without slow Python row-by-row iloc overhead
    windows = np.lib.stride_tricks.sliding_window_view(
        feature_values, window_shape=lookback, axis=0
    )
    # sliding_window_view puts window axis last -> transpose to (n_samples, lookback, n_features)
    x_seq = np.ascontiguousarray(windows[:n_samples].transpose(0, 2, 1))
    if x_seq.shape != (n_samples, lookback, n_features):
        raise RuntimeError(f"Unexpected sequence shape: {x_seq.shape}")

    y = target_values[lookback:]
    timestamps = df.index[lookback:]
    return x_seq, y, timestamps
