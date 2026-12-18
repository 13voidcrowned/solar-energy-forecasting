"""Scikit-learn HistGradientBoosting forecaster with quantile prediction intervals."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from solar_forecast.models.base import BaseForecaster, PredictionResult


def _flatten_sequences(x_seq: np.ndarray) -> np.ndarray:
    """Flatten 3D sequences (N, lookback, features) into 2D tabular matrices."""
    if x_seq.ndim != 3:
        raise ValueError(f"Expected 3D sequence array, got shape {x_seq.shape}")
    return x_seq.reshape(x_seq.shape[0], -1)


class QuantileGBMForecaster(BaseForecaster):
    """Gradient-boosted tree forecaster producing median (P50) and P10/P90 bounds."""

    model_type = "gbm"

    def __init__(
        self,
        max_iter: int = 300,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        random_state: int = 42,
    ) -> None:
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state

        self.point_model = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=random_state,
            early_stopping=True,
            n_iter_no_change=25,
        )
        quantile_iter = max(80, min(max_iter, 200))
        self.lower_model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.10,
            max_iter=quantile_iter,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=random_state,
            early_stopping=False,
        )
        self.upper_model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.90,
            max_iter=quantile_iter,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=random_state,
            early_stopping=False,
        )
        self._is_fitted = False

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> dict[str, Any]:
        x_flat = _flatten_sequences(x_train)
        y_arr = np.asarray(y_train, dtype=np.float64)

        self.point_model.fit(x_flat, y_arr)
        self.lower_model.fit(x_flat, y_arr)
        self.upper_model.fit(x_flat, y_arr)
        self._is_fitted = True

        history: dict[str, Any] = {
            "n_iter_point": int(self.point_model.n_iter_),
            "train_samples": int(len(y_arr)),
        }
        if x_val is not None and y_val is not None and len(y_val) > 0:
            val_pred = self.predict(x_val)
            history["val_mae"] = float(np.mean(np.abs(np.asarray(y_val) - val_pred)))
        return history

    def predict(self, x_seq: np.ndarray) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("QuantileGBMForecaster must be fitted before calling predict.")
        x_flat = _flatten_sequences(x_seq)
        preds = self.point_model.predict(x_flat)
        return np.clip(preds, 0.0, 1400.0)

    def predict_with_intervals(self, x_seq: np.ndarray) -> PredictionResult:
        if not self._is_fitted:
            raise RuntimeError("QuantileGBMForecaster must be fitted before calling predict.")
        x_flat = _flatten_sequences(x_seq)
        point = np.clip(self.point_model.predict(x_flat), 0.0, 1400.0)
        raw_lower = np.clip(self.lower_model.predict(x_flat), 0.0, 1400.0)
        raw_upper = np.clip(self.upper_model.predict(x_flat), 0.0, 1400.0)

        # Enforce quantile monotonicity (lower <= point <= upper)
        lower = np.minimum(raw_lower, point)
        upper = np.maximum(raw_upper, point)
        return PredictionResult(point=point, lower=lower, upper=upper)

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "point_model": self.point_model,
                "lower_model": self.lower_model,
                "upper_model": self.upper_model,
                "params": {
                    "max_iter": self.max_iter,
                    "learning_rate": self.learning_rate,
                    "max_depth": self.max_depth,
                    "random_state": self.random_state,
                },
            },
            directory / "gbm_models.joblib",
        )

    @classmethod
    def load(cls, directory: Path) -> "QuantileGBMForecaster":
        payload = joblib.load(Path(directory) / "gbm_models.joblib")
        instance = cls(**payload["params"])
        instance.point_model = payload["point_model"]
        instance.lower_model = payload["lower_model"]
        instance.upper_model = payload["upper_model"]
        instance._is_fitted = True
        return instance
