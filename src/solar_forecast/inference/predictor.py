"""Inference engine supporting single-step and recursive multi-horizon solar forecasting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from solar_forecast.data.preprocessing import clean_solar_dataframe
from solar_forecast.features.engineering import compute_clearness_index, engineer_features
from solar_forecast.models.base import ModelBundle


@dataclass(frozen=True)
class ForecastStep:
    """Single hourly forecast point with uncertainty bounds."""

    timestamp: str
    horizon_hour: int
    predicted_ghi: float
    lower_p10: float
    upper_p90: float
    is_daytime: bool


class SolarPredictor:
    """Stateful inference service backed by a persisted ModelBundle."""

    def __init__(self, bundle: ModelBundle, timezone: str = "Asia/Kolkata") -> None:
        self.bundle = bundle
        self.timezone = str(bundle.metadata.get("timezone", timezone))

    @classmethod
    def from_dir(cls, model_dir: Path) -> "SolarPredictor":
        """Load a predictor from a saved artifact directory."""
        bundle = ModelBundle.load(Path(model_dir))
        return cls(bundle=bundle)

    def _prepare_history(self, history_df: pd.DataFrame) -> pd.DataFrame:
        """Clean historical records and preserve at least lookback_hours continuous rows."""
        cleaned = clean_solar_dataframe(
            history_df,
            timezone=self.timezone,
            enforce_hourly_grid=True,
            drop_nighttime=False,
        )
        lookback = self.bundle.lookback_hours
        if len(cleaned) < lookback:
            raise ValueError(
                f"At least {lookback} hourly observations are required for inference, "
                f"got {len(cleaned)}."
            )
        return cleaned

    def predict(
        self,
        history_df: pd.DataFrame,
        horizon_hours: int = 1,
    ) -> list[ForecastStep]:
        """Forecast GHI recursively for ``horizon_hours`` (1 to 48 hours ahead)."""
        if not 1 <= horizon_hours <= 48:
            raise ValueError(f"horizon_hours must be between 1 and 48, got {horizon_hours}")

        working = self._prepare_history(history_df)
        lookback = self.bundle.lookback_hours
        feature_cols = self.bundle.feature_names
        results: list[ForecastStep] = []

        for step in range(1, horizon_hours + 1):
            featured = engineer_features(working, drop_na=False)
            # Backfill initial lag NaNs only if caller provided fewer than lookback + 24 rows
            featured[feature_cols] = featured[feature_cols].bfill().ffill().fillna(0.0)

            recent = featured.iloc[-lookback:].copy()
            scaled_vals = self.bundle.scaler.transform(recent[feature_cols])
            x_input = scaled_vals.reshape(1, lookback, len(feature_cols)).astype(np.float32)

            pred = self.bundle.model.predict_with_intervals(x_input)
            point = float(pred.point[0])
            lower = float(pred.lower[0])
            upper = float(pred.upper[0])

            next_ts = working.index[-1] + pd.Timedelta(hours=1)

            # Use diurnal reference from 24h earlier when available for next-hour weather context
            if len(working) >= 24:
                ref_row = working.iloc[-24]
            else:
                ref_row = working.iloc[-1]

            next_zenith = float(ref_row["zenith"])
            is_daytime = next_zenith < 90.0
            if not is_daytime:
                point = 0.0
                lower = 0.0
                upper = 0.0

            results.append(
                ForecastStep(
                    timestamp=next_ts.isoformat(),
                    horizon_hour=step,
                    predicted_ghi=round(point, 2),
                    lower_p10=round(lower, 2),
                    upper_p90=round(upper, 2),
                    is_daytime=is_daytime,
                )
            )

            # Append predicted step to rolling history for subsequent recursive horizons
            ref_ghi = max(float(ref_row["ghi"]), 1.0)
            ratio = point / ref_ghi if (is_daytime and ref_row["ghi"] > 5.0) else 0.0
            est_dhi = float(np.clip(ref_row["dhi"] * ratio, 0.0, 1000.0)) if is_daytime else 0.0
            est_dni = float(np.clip(ref_row["dni"] * ratio, 0.0, 1200.0)) if is_daytime else 0.0
            # Recompute clearness index consistency via helper
            _ = compute_clearness_index([point], [next_zenith])

            next_row = pd.DataFrame(
                {
                    "dhi": [est_dhi],
                    "dni": [est_dni],
                    "ghi": [point],
                    "temp": [float(ref_row["temp"])],
                    "rh": [float(ref_row["rh"])],
                    "zenith": [next_zenith],
                    "year": [int(next_ts.year)],
                    "month": [int(next_ts.month)],
                    "day": [int(next_ts.day)],
                    "hour": [int(next_ts.hour)],
                },
                index=pd.DatetimeIndex([next_ts], name="timestamp"),
            )
            working = pd.concat([working, next_row])

        return results
