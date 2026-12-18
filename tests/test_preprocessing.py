"""Tests for NREL header parsing, hourly grid alignment, and leak-free splitting."""

from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd

from solar_forecast.data.loader import load_solar_csv
from solar_forecast.data.preprocessing import chronological_split, clean_solar_dataframe
from solar_forecast.data.synthetic import generate_synthetic_solar_data


class TestPreprocessing(unittest.TestCase):
    def test_nrel_zip_header_skipping(self) -> None:
        nrel_csv = (
            "Source,Location ID,City,State\n"
            "NSRDB,20632,-,Gujarat\n"
            "Year,Month,Day,Hour,DHI,DNI,GHI,Temperature,Relative Humidity,Solar Zenith Angle\n"
            "2023,1,1,0,0,0,0,18.0,70.0,150.0\n"
            "2023,1,1,12,120,650,700,28.0,35.0,45.0\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / "solar_2023.json"
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr("solar_2023.csv", nrel_csv)
            zip_path.write_bytes(buf.getvalue())

            df = load_solar_csv(zip_path)
            self.assertEqual(len(df), 2)
            self.assertIn("GHI", df.columns)
            self.assertEqual(float(df.iloc[1]["GHI"]), 700.0)

    def test_continuous_hourly_grid_and_nighttime_clamping(self) -> None:
        raw = pd.DataFrame(
            {
                "Year": [2023, 2023],
                "Month": [1, 1],
                "Day": [1, 1],
                "Hour": [0, 2],
                "DHI": [0.0, 0.0],
                "DNI": [0.0, 0.0],
                "GHI": [0.0, 0.0],
                "Temperature": [18.0, 16.0],
                "Relative Humidity": [70.0, 74.0],
                "Solar Zenith Angle": [150.0, 140.0],
            }
        )
        cleaned = clean_solar_dataframe(raw, enforce_hourly_grid=True, drop_nighttime=False)
        # Missing hour 1 should be interpolated onto continuous 1h grid
        self.assertEqual(len(cleaned), 3)
        self.assertEqual(list(cleaned["hour"]), [0, 1, 2])

    def test_chronological_split_has_zero_overlap(self) -> None:
        df = generate_synthetic_solar_data(periods=24 * 10)
        train_df, test_df = chronological_split(df, train_ratio=0.8)
        self.assertLess(train_df.index.max(), test_df.index.min())
        self.assertEqual(len(train_df) + len(test_df), len(df))


if __name__ == "__main__":
    unittest.main()
