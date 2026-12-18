"""Physics-inspired synthetic solar irradiance generator for demos, CI, and testing."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_solar_data(
    start: str = "2023-01-01",
    periods: int = 24 * 120,
    timezone: str = "Asia/Kolkata",
    latitude_deg: float = 22.3,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic hourly solar irradiance and meteorological time series.

    Useful for running end-to-end training, inference, API/dashboard demos, and CI
    verification without requiring an external NREL API key.
    """
    rng = np.random.default_rng(seed)
    index = pd.date_range(start=start, periods=periods, freq="1h", tz=timezone, name="timestamp")

    day_of_year = index.dayofyear.to_numpy(dtype=float)
    hour = index.hour.to_numpy(dtype=float)

    # Approximate solar declination & solar zenith angle
    declination = np.radians(23.44) * np.sin(2.0 * np.pi * (day_of_year - 81.0) / 365.0)
    lat_rad = np.radians(latitude_deg)
    hour_angle = np.radians(15.0 * (hour - 12.0))

    cos_zenith = np.sin(lat_rad) * np.sin(declination) + np.cos(lat_rad) * np.cos(
        declination
    ) * np.cos(hour_angle)
    cos_zenith_clipped = np.clip(cos_zenith, -1.0, 1.0)
    zenith_deg = np.degrees(np.arccos(cos_zenith_clipped))

    # Smooth autocorrelated cloud cover factor (AR(1) process)
    cloud_state = np.zeros(periods, dtype=float)
    noise = rng.normal(0.0, 0.12, size=periods)
    for t in range(1, periods):
        cloud_state[t] = 0.85 * cloud_state[t - 1] + noise[t]
    transmittance = np.clip(0.78 - 0.25 * np.tanh(cloud_state), 0.15, 0.92)

    daytime = cos_zenith > 0.0
    extraterrestrial = 1361.0 * np.maximum(cos_zenith, 0.0)
    ghi = np.where(daytime, extraterrestrial * transmittance, 0.0)
    ghi = np.clip(ghi + np.where(daytime, rng.normal(0.0, 8.0, size=periods), 0.0), 0.0, 1300.0)

    diffuse_fraction = np.clip(1.0 - 0.8 * transmittance + rng.normal(0.0, 0.03, size=periods), 0.1, 0.95)
    dhi = np.where(daytime, ghi * diffuse_fraction, 0.0)
    dni = np.where(
        daytime & (cos_zenith > 0.05),
        np.clip((ghi - dhi) / np.maximum(cos_zenith, 0.05), 0.0, 1100.0),
        0.0,
    )

    # Diurnal + seasonal temperature & relative humidity
    seasonal_temp = 27.0 + 7.0 * np.sin(2.0 * np.pi * (day_of_year - 105.0) / 365.0)
    diurnal_temp = 6.0 * np.sin(2.0 * np.pi * (hour - 9.0) / 24.0)
    temp = seasonal_temp + diurnal_temp + rng.normal(0.0, 1.0, size=periods)

    rh = np.clip(
        68.0 - 2.2 * diurnal_temp + 12.0 * (1.0 - transmittance) + rng.normal(0.0, 2.5, size=periods),
        12.0,
        98.0,
    )

    return pd.DataFrame(
        {
            "year": index.year,
            "month": index.month,
            "day": index.day,
            "hour": index.hour,
            "dhi": np.round(dhi, 2),
            "dni": np.round(dni, 2),
            "ghi": np.round(ghi, 2),
            "temp": np.round(temp, 2),
            "rh": np.round(rh, 2),
            "zenith": np.round(zenith_deg, 2),
        },
        index=index,
    )
