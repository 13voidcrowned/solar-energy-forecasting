"""Forecasting model abstractions, implementations, and artifact serialization."""

from __future__ import annotations

from solar_forecast.models.base import BaseForecaster, ModelBundle, PredictionResult
from solar_forecast.models.gbm import QuantileGBMForecaster

__all__ = [
    "BaseForecaster",
    "ModelBundle",
    "PredictionResult",
    "QuantileGBMForecaster",
    "create_forecaster",
]


def create_forecaster(model_type: str, **kwargs) -> BaseForecaster:
    """Instantiate a forecaster backend by name ('gbm' or 'lstm')."""
    normalized = model_type.strip().lower()
    if normalized == "gbm":
        return QuantileGBMForecaster(**kwargs)
    if normalized == "lstm":
        from solar_forecast.models.lstm import LSTMForecaster

        return LSTMForecaster(**kwargs)
    raise ValueError(f"Unsupported model_type '{model_type}'. Expected 'gbm' or 'lstm'.")
