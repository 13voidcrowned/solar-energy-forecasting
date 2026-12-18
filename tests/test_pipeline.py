"""End-to-end integration tests for training, bundle persistence, and multi-horizon inference."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from solar_forecast.config import TrainingConfig
from solar_forecast.data.synthetic import generate_synthetic_solar_data
from solar_forecast.inference import SolarPredictor
from solar_forecast.models import ModelBundle
from solar_forecast.training import train_pipeline


class TestPipeline(unittest.TestCase):
    def test_end_to_end_train_save_load_and_multistep_predict(self) -> None:
        df = generate_synthetic_solar_data(periods=24 * 45, seed=7)
        cfg = TrainingConfig(model_type="gbm", max_iter=40, lookback_hours=24, train_ratio=0.8)

        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "bundle"
            bundle = train_pipeline(df, output_dir=bundle_dir, config=cfg)

            self.assertTrue((bundle_dir / "metadata.json").is_file())
            self.assertTrue((bundle_dir / "scaler.joblib").is_file())
            self.assertTrue((bundle_dir / "gbm_models.joblib").is_file())
            self.assertTrue((bundle_dir / "eval_predictions.csv").is_file())

            # Synthetic series should achieve strong R^2 and reasonable MAE
            self.assertGreater(bundle.metrics["r2"], 0.75)
            self.assertLess(bundle.metrics["mae"], 80.0)

            loaded_bundle = ModelBundle.load(bundle_dir)
            self.assertEqual(loaded_bundle.feature_names, bundle.feature_names)

            predictor = SolarPredictor.from_dir(bundle_dir)
            forecasts = predictor.predict(df.tail(72), horizon_hours=24)
            self.assertEqual(len(forecasts), 24)
            for idx, step in enumerate(forecasts, start=1):
                self.assertEqual(step.horizon_hour, idx)
                self.assertGreaterEqual(step.predicted_ghi, 0.0)
                self.assertLessEqual(step.lower_p10, step.predicted_ghi + 1e-6)
                self.assertGreaterEqual(step.upper_p90, step.predicted_ghi - 1e-6)
                if not step.is_daytime:
                    self.assertEqual(step.predicted_ghi, 0.0)


if __name__ == "__main__":
    unittest.main()
