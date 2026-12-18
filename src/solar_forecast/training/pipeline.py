"""End-to-end leak-free training and evaluation pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

from solar_forecast.config import ALL_MODEL_FEATURES, TARGET_COLUMN, TrainingConfig
from solar_forecast.data.preprocessing import chronological_split, clean_solar_dataframe
from solar_forecast.features.engineering import build_sequence_dataset, engineer_features
from solar_forecast.models import ModelBundle, create_forecaster

logger = logging.getLogger(__name__)


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_lower: np.ndarray | None = None,
    y_upper: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute overall, daytime-only, and interval-coverage evaluation metrics."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    r2 = float(r2_score(y_t, y_p)) if len(y_t) > 1 and np.std(y_t) > 0 else 0.0

    metrics: dict[str, float] = {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "n_samples": int(len(y_t)),
    }

    daytime_mask = y_t > 0.0
    if np.any(daytime_mask):
        metrics["daytime_mae"] = round(
            float(mean_absolute_error(y_t[daytime_mask], y_p[daytime_mask])), 4
        )
        metrics["daytime_rmse"] = round(
            float(np.sqrt(mean_squared_error(y_t[daytime_mask], y_p[daytime_mask]))), 4
        )
        metrics["n_daytime_samples"] = int(np.sum(daytime_mask))

    if y_lower is not None and y_upper is not None:
        lo = np.asarray(y_lower, dtype=float)
        hi = np.asarray(y_upper, dtype=float)
        coverage = float(np.mean((y_t >= lo) & (y_t <= hi)))
        metrics["interval_coverage_80"] = round(coverage, 4)

    return metrics


def _build_model_kwargs(config: TrainingConfig) -> dict[str, Any]:
    if config.model_type.lower() == "gbm":
        return {
            "max_iter": config.max_iter,
            "learning_rate": config.learning_rate,
            "max_depth": config.max_depth,
            "random_state": config.random_state,
        }
    if config.model_type.lower() == "lstm":
        return {
            "units": config.lstm_units,
            "dropout": config.lstm_dropout,
            "epochs": config.lstm_epochs,
            "batch_size": config.lstm_batch_size,
        }
    return {}


def train_pipeline(
    raw_df: pd.DataFrame,
    output_dir: Path,
    config: TrainingConfig | None = None,
    timezone: str = "Asia/Kolkata",
) -> ModelBundle:
    """Run leak-free preprocessing, feature scaling, training, evaluation, and saving."""
    cfg = config or TrainingConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clean & align on continuous hourly timeline
    cleaned = clean_solar_dataframe(
        raw_df, timezone=timezone, enforce_hourly_grid=True, drop_nighttime=False
    )

    # 2. Strict chronological split BEFORE fitting any scaler
    train_raw, test_raw = chronological_split(cleaned, train_ratio=cfg.train_ratio)
    train_feat = engineer_features(train_raw, drop_na=True)

    # Include the last 24h of train_raw solely as causal lag context for the start of test_raw
    context_rows = min(24, len(train_raw))
    test_with_context = pd.concat([train_raw.iloc[-context_rows:], test_raw])
    test_feat_full = engineer_features(test_with_context, drop_na=True)
    test_feat = test_feat_full.loc[test_feat_full.index >= test_raw.index.min()].copy()

    # Further include lookback context rows from train_feat for the first test windows
    if len(train_feat) >= cfg.lookback_hours:
        seq_context = train_feat.iloc[-cfg.lookback_hours :]
        test_seq_input = pd.concat([seq_context, test_feat])
    else:
        test_seq_input = test_feat

    # 3. Fit MinMaxScaler ONLY on training features (zero data leakage)
    feature_cols = list(ALL_MODEL_FEATURES)
    scaler = MinMaxScaler()
    train_scaled = train_feat.copy()
    train_scaled[feature_cols] = scaler.fit_transform(train_feat[feature_cols])

    test_scaled = test_seq_input.copy()
    test_scaled[feature_cols] = scaler.transform(test_seq_input[feature_cols])

    # 4. Split training into train + validation chronologically
    x_train_all, y_train_all, ts_train_all = build_sequence_dataset(
        train_scaled, feature_cols=feature_cols, target_col=TARGET_COLUMN, lookback=cfg.lookback_hours
    )
    val_count = max(1, int(len(x_train_all) * cfg.val_ratio))
    if len(x_train_all) > val_count + 10:
        x_train, y_train = x_train_all[:-val_count], y_train_all[:-val_count]
        x_val, y_val = x_train_all[-val_count:], y_train_all[-val_count:]
    else:
        x_train, y_train = x_train_all, y_train_all
        x_val, y_val = None, None

    x_test, y_test, ts_test = build_sequence_dataset(
        test_scaled, feature_cols=feature_cols, target_col=TARGET_COLUMN, lookback=cfg.lookback_hours
    )
    # Keep only test targets strictly inside test_raw period
    test_mask = ts_test >= test_raw.index.min()
    x_test = x_test[test_mask]
    y_test = y_test[test_mask]
    ts_test = ts_test[test_mask]

    logger.info(
        "Sequences ready: train=%d, val=%d, test=%d (lookback=%dh, features=%d)",
        len(x_train),
        0 if x_val is None else len(x_val),
        len(x_test),
        cfg.lookback_hours,
        len(feature_cols),
    )

    # 5. Fit forecaster (model is trained BEFORE saving!)
    forecaster = create_forecaster(cfg.model_type, **_build_model_kwargs(cfg))
    fit_info = forecaster.fit(x_train, y_train, x_val=x_val, y_val=y_val)

    # 6. Evaluate on held-out test set
    test_preds = forecaster.predict_with_intervals(x_test)
    metrics = compute_regression_metrics(
        y_true=y_test,
        y_pred=test_preds.point,
        y_lower=test_preds.lower,
        y_upper=test_preds.upper,
    )
    logger.info("Test evaluation metrics: %s", metrics)

    # 7. Save model bundle + evaluation snapshot for dashboard/monitoring
    eval_df = pd.DataFrame(
        {
            "timestamp": ts_test.astype(str),
            "actual_ghi": np.round(y_test, 3),
            "predicted_ghi": np.round(test_preds.point, 3),
            "lower_p10": np.round(test_preds.lower, 3),
            "upper_p90": np.round(test_preds.upper, 3),
        }
    )
    eval_df.tail(500).to_csv(output_dir / "eval_predictions.csv", index=False)

    bundle = ModelBundle(
        model=forecaster,
        scaler=scaler,
        feature_names=feature_cols,
        lookback_hours=cfg.lookback_hours,
        metrics=metrics,
        metadata={
            "timezone": timezone,
            "train_start": str(train_raw.index.min()),
            "train_end": str(train_raw.index.max()),
            "test_start": str(test_raw.index.min()),
            "test_end": str(test_raw.index.max()),
            "train_rows": int(len(train_raw)),
            "test_rows": int(len(test_raw)),
            "fit_info": fit_info,
        },
    )
    bundle.save(output_dir)
    logger.info("Saved production model bundle to %s", output_dir)
    return bundle
