"""Tests for feature engineering, safe clearness index, and sequence shapes."""

from __future__ import annotations

import unittest

import numpy as np

from solar_forecast.config import ALL_MODEL_FEATURES
from solar_forecast.data.synthetic import generate_synthetic_solar_data
from solar_forecast.features.engineering import (
    build_sequence_dataset,
    compute_clearness_index,
    engineer_features,
)


class TestFeatures(unittest.TestCase):
    def test_clearness_index_handles_horizon_and_nighttime_safely(self) -> None:
        ghi = np.array([0.0, 50.0, 800.0, 2000.0])
        zenith = np.array([120.0, 89.9, 30.0, 20.0])
        kt = compute_clearness_index(ghi, zenith)
        self.assertTrue(np.all(np.isfinite(kt)))
        self.assertEqual(kt[0], 0.0)
        self.assertEqual(kt[1], 0.0)
        self.assertTrue(0.0 <= kt[2] <= 1.0)
        self.assertEqual(kt[3], 1.0)

    def test_engineer_features_and_sequence_shapes(self) -> None:
        df = generate_synthetic_solar_data(periods=24 * 5)
        featured = engineer_features(df, drop_na=True)
        # 24h lag drops first 24 rows
        self.assertEqual(len(featured), len(df) - 24)
        for col in ALL_MODEL_FEATURES:
            self.assertIn(col, featured.columns)

        lookback = 24
        x_seq, y, ts = build_sequence_dataset(featured, lookback=lookback)
        self.assertEqual(x_seq.shape, (len(featured) - lookback, lookback, len(ALL_MODEL_FEATURES)))
        self.assertEqual(y.shape, (len(featured) - lookback,))
        self.assertEqual(len(ts), len(y))
        # Ensure target timestamp is strictly 1 hour after the last timestamp in the window
        self.assertEqual(ts[0], featured.index[lookback])


if __name__ == "__main__":
    unittest.main()
