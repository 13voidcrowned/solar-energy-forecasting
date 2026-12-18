"""Command-line interface for Solar Energy Forecasting."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from solar_forecast.config import AppConfig, TrainingConfig
from solar_forecast.data import (
    NRELClient,
    generate_synthetic_solar_data,
    load_nrel_directory,
    load_solar_csv,
)
from solar_forecast.inference import SolarPredictor
from solar_forecast.logging_config import setup_logging
from solar_forecast.training import train_pipeline

logger = logging.getLogger(__name__)


def _load_input_path(path: Path):
    if path.is_dir():
        return load_nrel_directory(path)
    return load_solar_csv(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="solar-forecast",
        description="Production CLI for AI-Optimized Solar Energy (GHI) Forecasting.",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Override logging verbosity.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # demo
    p_demo = sub.add_parser("demo", help="Run end-to-end synthetic demo (train, eval, forecast).")
    p_demo.add_argument("--output", type=Path, default=None, help="Artifacts output directory.")
    p_demo.add_argument("--days", type=int, default=120, help="Days of synthetic hourly data.")
    p_demo.add_argument("--horizon", type=int, default=24, help="Forecast horizon in hours.")
    p_demo.add_argument("--model", default="gbm", choices=["gbm", "lstm"], help="Model backend.")

    # download
    p_dl = sub.add_parser("download", help="Download NREL NSRDB solar data using env credentials.")
    p_dl.add_argument("--output", type=Path, default=None, help="Directory for downloaded files.")

    # train
    p_train = sub.add_parser("train", help="Train and evaluate a forecasting model bundle.")
    p_train.add_argument("--input", type=Path, required=True, help="Input CSV/ZIP or directory.")
    p_train.add_argument("--output", type=Path, default=None, help="Artifacts output directory.")
    p_train.add_argument("--model", default="gbm", choices=["gbm", "lstm"], help="Model backend.")
    p_train.add_argument("--lookback", type=int, default=24, help="Lookback window in hours.")
    p_train.add_argument("--train-ratio", type=float, default=0.8, help="Chronological train split ratio.")

    # predict
    p_pred = sub.add_parser("predict", help="Generate multi-horizon GHI forecast from CSV history.")
    p_pred.add_argument("--input", type=Path, required=True, help="Historical hourly CSV file.")
    p_pred.add_argument("--model-dir", type=Path, default=None, help="Saved model bundle directory.")
    p_pred.add_argument("--horizon", type=int, default=24, help="Forecast horizon (1-48 hours).")

    # serve
    p_serve = sub.add_parser("serve", help="Start the FastAPI inference REST server.")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--model-dir", type=Path, default=None)

    # dashboard
    p_dash = sub.add_parser("dashboard", help="Launch the Streamlit dashboard.")
    p_dash.add_argument("--port", type=int, default=8501)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = AppConfig.from_env()
    setup_logging(args.log_level or cfg.log_level)

    if args.command == "demo":
        output_dir = args.output or cfg.artifacts_dir
        raw_df = generate_synthetic_solar_data(periods=24 * args.days, timezone=cfg.nrel.timezone)
        t_cfg = TrainingConfig(model_type=args.model)
        bundle = train_pipeline(
            raw_df, output_dir=output_dir, config=t_cfg, timezone=cfg.nrel.timezone
        )
        predictor = SolarPredictor(bundle=bundle, timezone=cfg.nrel.timezone)
        forecasts = predictor.predict(raw_df.tail(72), horizon_hours=args.horizon)
        print(
            json.dumps(
                {
                    "artifacts_dir": str(output_dir),
                    "metrics": bundle.metrics,
                    "sample_forecasts": [asdict(f) for f in forecasts[:6]],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "download":
        output_dir = args.output or cfg.raw_data_dir
        client = NRELClient(cfg.nrel)
        paths = client.download_all(output_dir=output_dir)
        print(json.dumps({"downloaded": [str(p) for p in paths]}, indent=2))
        return 0

    if args.command == "train":
        output_dir = args.output or cfg.artifacts_dir
        raw_df = _load_input_path(args.input)
        t_cfg = TrainingConfig(
            model_type=args.model,
            lookback_hours=args.lookback,
            train_ratio=args.train_ratio,
        )
        bundle = train_pipeline(
            raw_df, output_dir=output_dir, config=t_cfg, timezone=cfg.nrel.timezone
        )
        print(json.dumps({"artifacts_dir": str(output_dir), "metrics": bundle.metrics}, indent=2))
        return 0

    if args.command == "predict":
        model_dir = args.model_dir or cfg.artifacts_dir
        history_df = load_solar_csv(args.input)
        predictor = SolarPredictor.from_dir(model_dir)
        forecasts = predictor.predict(history_df, horizon_hours=args.horizon)
        print(json.dumps([asdict(f) for f in forecasts], indent=2))
        return 0

    if args.command == "serve":
        try:
            import uvicorn
        except ImportError as exc:
            raise ImportError(
                "Uvicorn is required to serve the API. Install with: pip install -e '.[api]'"
            ) from exc
        from solar_forecast.api.app import create_app

        app = create_app(artifacts_dir=args.model_dir or cfg.artifacts_dir)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if args.command == "dashboard":
        dash_path = Path(__file__).parent / "dashboard" / "app.py"
        cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(dash_path),
            "--server.port",
            str(args.port),
        ]
        return subprocess.call(cmd)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
