"""Configuration management for the solar forecasting pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(dotenv_path: Path | None = None) -> None:
    """Load key=value pairs from a .env file into os.environ if not already set."""
    candidate = dotenv_path or Path.cwd() / ".env"
    if not candidate.is_file():
        return
    for raw_line in candidate.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


CORE_METEOROLOGICAL_FEATURES: tuple[str, ...] = (
    "dhi",
    "dni",
    "temp",
    "rh",
    "zenith",
)

ENGINEERED_FEATURES: tuple[str, ...] = (
    "hour_sin",
    "hour_cos",
    "day_of_year_sin",
    "day_of_year_cos",
    "ghi_lag_1h",
    "ghi_lag_24h",
    "ghi_roll_mean_3h",
    "ghi_roll_mean_24h",
    "clearness_index",
)

ALL_MODEL_FEATURES: tuple[str, ...] = CORE_METEOROLOGICAL_FEATURES + ENGINEERED_FEATURES

TARGET_COLUMN = "ghi"


@dataclass(frozen=True)
class NRELConfig:
    """Configuration for downloading data from NREL NSRDB."""

    api_key: str = ""
    email: str = ""
    base_url: str = "https://developer.nrel.gov/api/nsrdb/v2/solar/suny-india-download.json"
    points: tuple[str, ...] = ("20632",)
    years: tuple[str, ...] = tuple(str(y) for y in range(2000, 2015))
    attributes: str = (
        "dhi,dni,surface_temperature,relative_humidity,ghi,"
        "total_precipitable_water,solar_zenith_angle"
    )
    interval: str = "60"
    timezone: str = "Asia/Kolkata"
    request_timeout_s: int = 60
    rate_limit_delay_s: float = 1.0
    max_retries: int = 3


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for preprocessing, splitting, and model training."""

    lookback_hours: int = 24
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    model_type: str = "gbm"
    random_state: int = 42
    max_iter: int = 300
    learning_rate: float = 0.05
    max_depth: int = 6
    lstm_units: int = 64
    lstm_epochs: int = 50
    lstm_batch_size: int = 32
    lstm_dropout: float = 0.2
    daytime_zenith_threshold: float = 90.0


@dataclass(frozen=True)
class AppConfig:
    """Top-level application paths and runtime configuration."""

    raw_data_dir: Path = Path("data/raw")
    processed_data_path: Path = Path("data/processed/solar_data_processed.csv")
    artifacts_dir: Path = Path("artifacts/latest")
    log_level: str = "INFO"
    nrel: NRELConfig = field(default_factory=NRELConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @classmethod
    def from_env(cls, dotenv_path: Path | None = None) -> "AppConfig":
        """Create configuration populated from environment variables and optional .env."""
        _load_dotenv(dotenv_path)
        points_raw = os.getenv("NREL_POINTS", "20632")
        points = tuple(p.strip() for p in points_raw.split(",") if p.strip())
        years_raw = os.getenv("NREL_YEARS", "")
        years = (
            tuple(y.strip() for y in years_raw.split(",") if y.strip())
            if years_raw
            else NRELConfig.years
        )
        nrel = NRELConfig(
            api_key=os.getenv("NREL_API_KEY", ""),
            email=os.getenv("NREL_EMAIL", ""),
            base_url=os.getenv("NREL_BASE_URL", NRELConfig.base_url),
            points=points or NRELConfig.points,
            years=years,
            timezone=os.getenv("SOLAR_TIMEZONE", NRELConfig.timezone),
        )
        training = TrainingConfig(
            lookback_hours=int(os.getenv("SOLAR_LOOKBACK_HOURS", "24")),
            train_ratio=float(os.getenv("SOLAR_TRAIN_RATIO", "0.8")),
            model_type=os.getenv("SOLAR_MODEL_TYPE", "gbm"),
        )
        return cls(
            raw_data_dir=Path(os.getenv("SOLAR_RAW_DATA_DIR", "data/raw")),
            processed_data_path=Path(
                os.getenv("SOLAR_PROCESSED_DATA_PATH", "data/processed/solar_data_processed.csv")
            ),
            artifacts_dir=Path(os.getenv("SOLAR_ARTIFACTS_DIR", "artifacts/latest")),
            log_level=os.getenv("SOLAR_LOG_LEVEL", "INFO"),
            nrel=nrel,
            training=training,
        )
