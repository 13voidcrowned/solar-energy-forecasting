"""Data ingestion, NREL NSRDB download, preprocessing, and synthetic data helpers."""

from __future__ import annotations

from solar_forecast.data.downloader import NRELClient, NRELDownloadError
from solar_forecast.data.loader import load_nrel_directory, load_solar_csv
from solar_forecast.data.preprocessing import (
    chronological_split,
    clean_solar_dataframe,
    validate_solar_dataframe,
)
from solar_forecast.data.synthetic import generate_synthetic_solar_data

__all__ = [
    "NRELClient",
    "NRELDownloadError",
    "load_nrel_directory",
    "load_solar_csv",
    "clean_solar_dataframe",
    "validate_solar_dataframe",
    "chronological_split",
    "generate_synthetic_solar_data",
]
