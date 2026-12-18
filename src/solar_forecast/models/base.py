"""Base forecaster interface and versioned artifact bundle persistence."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np


@dataclass(frozen=True)
class PredictionResult:
    """Point forecast accompanied by calibrated lower/upper confidence bounds."""

    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


class BaseForecaster(ABC):
    """Abstract base class for sequence-based solar GHI forecasters."""

    model_type: str = "base"

    @abstractmethod
    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Train the model on 3D sequence arrays (n_samples, lookback, n_features)."""

    @abstractmethod
    def predict(self, x_seq: np.ndarray) -> np.ndarray:
        """Return 1D point predictions for input sequence windows."""

    @abstractmethod
    def predict_with_intervals(self, x_seq: np.ndarray) -> PredictionResult:
        """Return point predictions with lower (P10) and upper (P90) uncertainty bounds."""

    @abstractmethod
    def save(self, directory: Path) -> None:
        """Persist model weights/estimators into ``directory``."""

    @classmethod
    @abstractmethod
    def load(cls, directory: Path) -> "BaseForecaster":
        """Restore a persisted model instance from ``directory``."""


class ModelBundle:
    """Serializable bundle containing model, feature scaler, schema, and metrics."""

    def __init__(
        self,
        model: BaseForecaster,
        scaler: Any,
        feature_names: list[str],
        lookback_hours: int,
        metrics: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.scaler = scaler
        self.feature_names = list(feature_names)
        self.lookback_hours = int(lookback_hours)
        self.metrics = metrics or {}
        self.metadata = metadata or {}

    def save(self, output_dir: Path) -> Path:
        """Save model, scaler, and JSON metadata atomically into output_dir."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        self.model.save(output_dir)
        joblib.dump(self.scaler, output_dir / "scaler.joblib")

        payload = {
            "model_type": self.model.model_type,
            "feature_names": self.feature_names,
            "lookback_hours": self.lookback_hours,
            "metrics": self.metrics,
            "metadata": {
                **self.metadata,
                "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        }
        (output_dir / "metadata.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        return output_dir

    @classmethod
    def load(cls, model_dir: Path) -> "ModelBundle":
        """Load a saved ModelBundle from disk."""
        model_dir = Path(model_dir)
        meta_path = model_dir / "metadata.json"
        scaler_path = model_dir / "scaler.joblib"

        if not meta_path.is_file():
            raise FileNotFoundError(f"Model metadata not found: {meta_path}")
        if not scaler_path.is_file():
            raise FileNotFoundError(f"Feature scaler not found: {scaler_path}")

        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        scaler = joblib.load(scaler_path)
        model_type = payload["model_type"]

        if model_type == "gbm":
            from solar_forecast.models.gbm import QuantileGBMForecaster

            model: BaseForecaster = QuantileGBMForecaster.load(model_dir)
        elif model_type == "lstm":
            from solar_forecast.models.lstm import LSTMForecaster

            model = LSTMForecaster.load(model_dir)
        else:
            raise ValueError(f"Unknown model_type in metadata: {model_type}")

        return cls(
            model=model,
            scaler=scaler,
            feature_names=payload["feature_names"],
            lookback_hours=int(payload["lookback_hours"]),
            metrics=payload.get("metrics", {}),
            metadata=payload.get("metadata", {}),
        )
