"""Tests for predictor validation and optional FastAPI endpoints."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

from solar_forecast.config import TrainingConfig
from solar_forecast.data.synthetic import generate_synthetic_solar_data
from solar_forecast.inference import SolarPredictor
from solar_forecast.training import train_pipeline


class TestInferenceAndAPI(unittest.TestCase):
    def test_predictor_rejects_insufficient_history_and_invalid_horizon(self) -> None:
        df = generate_synthetic_solar_data(periods=24 * 30, seed=11)
        cfg = TrainingConfig(model_type="gbm", max_iter=20, lookback_hours=24)

        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "bundle"
            train_pipeline(df, output_dir=bundle_dir, config=cfg)
            predictor = SolarPredictor.from_dir(bundle_dir)

            with self.assertRaises(ValueError):
                predictor.predict(df.tail(10), horizon_hours=1)
            with self.assertRaises(ValueError):
                predictor.predict(df.tail(48), horizon_hours=0)
            with self.assertRaises(ValueError):
                predictor.predict(df.tail(48), horizon_hours=72)

    @unittest.skipUnless(
        importlib.util.find_spec("fastapi") is not None
        and importlib.util.find_spec("httpx") is not None,
        "fastapi/httpx optional dependencies not installed",
    )
    def test_fastapi_endpoints(self) -> None:
        from fastapi.testclient import TestClient
        from solar_forecast.api.app import create_app

        df = generate_synthetic_solar_data(periods=24 * 30, seed=13)
        cfg = TrainingConfig(model_type="gbm", max_iter=20, lookback_hours=24)

        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "bundle"
            train_pipeline(df, output_dir=bundle_dir, config=cfg)
            app = create_app(artifacts_dir=bundle_dir)
            with TestClient(app) as client:
                self.assertEqual(client.get("/health").status_code, 200)
                self.assertEqual(client.get("/ready").status_code, 200)
                obs = [
                    {
                        "timestamp": ts.isoformat(),
                        "dhi": float(row["dhi"]),
                        "dni": float(row["dni"]),
                        "ghi": float(row["ghi"]),
                        "temp": float(row["temp"]),
                        "rh": float(row["rh"]),
                        "zenith": float(row["zenith"]),
                    }
                    for ts, row in df.tail(48).iterrows()
                ]
                resp = client.post("/predict", json={"horizon_hours": 6, "observations": obs})
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(len(resp.json()["forecasts"]), 6)


if __name__ == "__main__":
    unittest.main()
