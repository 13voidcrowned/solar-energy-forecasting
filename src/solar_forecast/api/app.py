"""FastAPI REST inference service for solar GHI forecasting."""

from __future__ import annotations

import logging
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from solar_forecast import __version__
from solar_forecast.inference import SolarPredictor

logger = logging.getLogger(__name__)


def _require_fastapi():
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise ImportError(
            "FastAPI and Pydantic are required to run the API server. "
            "Install them with: pip install -e '.[api]'"
        ) from exc
    return FastAPI, HTTPException, BaseModel, Field


def create_app(artifacts_dir: Path | None = None) -> Any:
    """Create and configure the FastAPI application instance."""
    FastAPI, HTTPException, BaseModel, Field = _require_fastapi()

    resolved_dir = Path(
        artifacts_dir or os.getenv("SOLAR_ARTIFACTS_DIR", "artifacts/latest")
    )

    class SolarObservation(BaseModel):
        timestamp: str = Field(..., description="ISO-8601 timestamp")
        dhi: float = Field(..., ge=0.0, le=1000.0)
        dni: float = Field(..., ge=0.0, le=1200.0)
        ghi: float = Field(..., ge=0.0, le=1400.0)
        temp: float = Field(..., ge=-50.0, le=70.0)
        rh: float = Field(..., ge=0.0, le=100.0)
        zenith: float = Field(..., ge=0.0, le=180.0)

    class PredictRequest(BaseModel):
        horizon_hours: int = Field(default=1, ge=1, le=48)
        observations: list[SolarObservation] = Field(..., min_length=24)

    class ForecastItem(BaseModel):
        timestamp: str
        horizon_hour: int
        predicted_ghi: float
        lower_p10: float
        upper_p90: float
        is_daytime: bool

    class PredictResponse(BaseModel):
        horizon_hours: int
        model_type: str
        forecasts: list[ForecastItem]

    app = FastAPI(
        title="Solar GHI Forecasting API",
        version=__version__,
        description="Production multi-horizon Global Horizontal Irradiance (GHI) forecasting service.",
    )
    app.state.artifacts_dir = resolved_dir
    app.state.predictor = None

    def _get_predictor() -> SolarPredictor:
        if app.state.predictor is None:
            if not (app.state.artifacts_dir / "metadata.json").is_file():
                raise HTTPException(
                    status_code=503,
                    detail=f"Model artifact not found at {app.state.artifacts_dir}. Train a model first.",
                )
            app.state.predictor = SolarPredictor.from_dir(app.state.artifacts_dir)
        return app.state.predictor

    @app.on_event("startup")
    def _startup_load() -> None:
        if (app.state.artifacts_dir / "metadata.json").is_file():
            app.state.predictor = SolarPredictor.from_dir(app.state.artifacts_dir)
            logger.info("Loaded model bundle from %s", app.state.artifacts_dir)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/ready")
    def ready() -> dict[str, str]:
        predictor = _get_predictor()
        return {"status": "ready", "model_type": predictor.bundle.model.model_type}

    @app.get("/model/info")
    def model_info() -> dict[str, Any]:
        predictor = _get_predictor()
        return {
            "model_type": predictor.bundle.model.model_type,
            "lookback_hours": predictor.bundle.lookback_hours,
            "feature_names": predictor.bundle.feature_names,
            "metrics": predictor.bundle.metrics,
            "metadata": predictor.bundle.metadata,
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        predictor = _get_predictor()
        records = [obs.model_dump() for obs in request.observations]
        df = pd.DataFrame(records)
        try:
            forecasts = predictor.predict(df, horizon_hours=request.horizon_hours)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return PredictResponse(
            horizon_hours=request.horizon_hours,
            model_type=predictor.bundle.model.model_type,
            forecasts=[ForecastItem(**asdict(step)) for step in forecasts],
        )

    return app


def get_default_app() -> Any:
    """Factory entrypoint used by Uvicorn (`solar_forecast.api.app:get_default_app`)."""
    return create_app()
