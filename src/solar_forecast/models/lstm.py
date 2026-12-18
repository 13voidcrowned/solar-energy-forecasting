"""Optional TensorFlow/Keras LSTM forecaster with proper training lifecycle and bounds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from solar_forecast.models.base import BaseForecaster, PredictionResult


def _import_keras():
    try:
        from tensorflow import keras  # type: ignore

        return keras
    except ImportError as exc:
        raise ImportError(
            "TensorFlow/Keras is not installed. Install optional deep-learning "
            "dependencies with: pip install -e '.[dl]'"
        ) from exc


class LSTMForecaster(BaseForecaster):
    """Sequence-to-one LSTM forecaster with residual quantile prediction intervals."""

    model_type = "lstm"

    def __init__(
        self,
        units: int = 64,
        dropout: float = 0.2,
        epochs: int = 50,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
    ) -> None:
        self.units = units
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.model: Any = None
        self.residual_q10: float = -40.0
        self.residual_q90: float = 40.0

    def _build_model(self, lookback: int, n_features: int) -> Any:
        keras = _import_keras()
        model = keras.Sequential(
            [
                keras.Input(shape=(lookback, n_features)),
                keras.layers.LSTM(self.units),
                keras.layers.Dropout(self.dropout),
                keras.layers.Dense(1),
            ]
        )
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="mae",
        )
        return model

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> dict[str, Any]:
        keras = _import_keras()
        if x_train.ndim != 3:
            raise ValueError(f"Expected 3D array for LSTM, got shape {x_train.shape}")

        self.model = self._build_model(x_train.shape[1], x_train.shape[2])
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss" if x_val is not None else "loss",
                patience=6,
                restore_best_weights=True,
            )
        ]

        fit_kwargs: dict[str, Any] = {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "callbacks": callbacks,
            "verbose": 1,
        }
        if x_val is not None and y_val is not None and len(y_val) > 0:
            fit_kwargs["validation_data"] = (x_val, y_val)

        history = self.model.fit(x_train, y_train, **fit_kwargs)

        # Calibrate conformal residual intervals on validation (or training) residuals
        cal_x = x_val if (x_val is not None and len(x_val) > 0) else x_train
        cal_y = y_val if (y_val is not None and len(y_val) > 0) else y_train
        residuals = np.asarray(cal_y, dtype=float) - self.predict(cal_x)
        self.residual_q10 = float(np.quantile(residuals, 0.10))
        self.residual_q90 = float(np.quantile(residuals, 0.90))

        return {
            "epochs_run": len(history.history.get("loss", [])),
            "final_train_loss": float(history.history["loss"][-1]),
            "final_val_loss": float(history.history["val_loss"][-1])
            if "val_loss" in history.history
            else None,
        }

    def predict(self, x_seq: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("LSTMForecaster must be fitted or loaded before predict.")
        preds = self.model.predict(x_seq, verbose=0).reshape(-1)
        return np.clip(preds, 0.0, 1400.0)

    def predict_with_intervals(self, x_seq: np.ndarray) -> PredictionResult:
        point = self.predict(x_seq)
        lower = np.clip(point + self.residual_q10, 0.0, 1400.0)
        upper = np.clip(point + self.residual_q90, 0.0, 1400.0)
        return PredictionResult(
            point=point,
            lower=np.minimum(lower, point),
            upper=np.maximum(upper, point),
        )

    def save(self, directory: Path) -> None:
        if self.model is None:
            raise RuntimeError("Cannot save an unfitted LSTMForecaster.")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save(directory / "lstm_model.keras")
        config = {
            "units": self.units,
            "dropout": self.dropout,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "residual_q10": self.residual_q10,
            "residual_q90": self.residual_q90,
        }
        (directory / "lstm_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "LSTMForecaster":
        keras = _import_keras()
        directory = Path(directory)
        config = json.loads((directory / "lstm_config.json").read_text(encoding="utf-8"))
        instance = cls(
            units=config["units"],
            dropout=config["dropout"],
            epochs=config["epochs"],
            batch_size=config["batch_size"],
            learning_rate=config["learning_rate"],
        )
        instance.residual_q10 = float(config["residual_q10"])
        instance.residual_q90 = float(config["residual_q90"])
        instance.model = keras.models.load_model(directory / "lstm_model.keras")
        return instance
