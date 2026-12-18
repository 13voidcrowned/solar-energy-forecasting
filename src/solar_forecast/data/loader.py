"""Loaders for NREL NSRDB archives (ZIP/JSON/CSV) and standard solar CSV files."""

from __future__ import annotations

import io
import logging
import zipfile
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

NREL_TO_STANDARD_COLUMNS = {
    "Year": "year",
    "Month": "month",
    "Day": "day",
    "Hour": "hour",
    "DHI": "dhi",
    "DNI": "dni",
    "GHI": "ghi",
    "Temperature": "temp",
    "Relative Humidity": "rh",
    "Solar Zenith Angle": "zenith",
}


def _read_nrel_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Parse raw NREL CSV bytes, automatically skipping metadata header rows if present."""
    text = raw_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()
    header_idx = 0
    for idx, line in enumerate(lines[:10]):
        cols = {c.strip() for c in line.split(",")}
        if {"Year", "Month", "Day", "Hour"}.issubset(cols) or {
            "year",
            "month",
            "day",
            "hour",
        }.issubset(cols) or "timestamp" in cols:
            header_idx = idx
            break
    return pd.read_csv(io.StringIO(text), skiprows=header_idx)


def load_solar_csv(path: Path) -> pd.DataFrame:
    """Load a single solar data file (.csv, .zip, or NREL .json wrapping a ZIP archive)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Solar data file not found: {path}")

    raw_bytes = path.read_bytes()
    if raw_bytes[:2] == b"PK" or path.suffix.lower() == ".zip":
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as archive:
            csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            target_name = csv_names[0] if csv_names else archive.namelist()[0]
            with archive.open(target_name) as handle:
                return _read_nrel_csv_bytes(handle.read())

    return _read_nrel_csv_bytes(raw_bytes)


def load_nrel_directory(input_dir: Path) -> pd.DataFrame:
    """Load and concatenate all NREL solar files from a directory."""
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {input_dir}")

    files = sorted(
        p
        for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".csv", ".zip", ".json"}
    )
    if not files:
        raise FileNotFoundError(f"No .csv, .zip, or .json files found in {input_dir}")

    frames: list[pd.DataFrame] = []
    for file_path in files:
        frame = load_solar_csv(file_path)
        logger.info("Loaded %s (%d rows)", file_path.name, len(frame))
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)
    logger.info("Merged %d files into %d rows", len(frames), len(combined))
    return combined
