# AI-Optimized Solar Energy (GHI) Forecasting

Production-grade hourly **Global Horizontal Irradiance (GHI)** forecasting pipeline, multi-horizon inference engine, FastAPI REST service, and Streamlit monitoring dashboard.

---

## Overview

This repository transforms an exploratory NREL NSRDB solar irradiance notebook into a modular, testable, container-ready Python package (`solar_forecast`).

### Key Engineering Improvements Over the Original Prototype
- **Zero Data Leakage**: Chronological train/test split is performed strictly *before* fitting `MinMaxScaler`, and the fitted scaler is persisted inside the versioned `ModelBundle` alongside the model and schema.
- **Continuous Hourly Alignment**: Preserves a continuous `1h` time grid (with nighttime irradiance clamped at `zenith >= 90°`) before computing `24h` lags and sliding lookback windows, preventing sunset-to-sunrise lag jumps.
- **Trained Model Persistence**: Fixes the prototype bug where the model was saved before `.fit()`, and adds `EarlyStopping` + calibrated **P10–P90 prediction intervals**.
- **Multi-Horizon Forecasting (1h–48h)**: Supports single-step and recursive multi-step forecasting with physical bounds and daytime gating.
- **Pluggable Model Backends**:
  - `gbm` (default): Scikit-learn `HistGradientBoostingRegressor` ensemble (`P10`, `P50`, `P90` quantile estimators) — fast, CPU-friendly, Python 3.10–3.13 compatible.
  - `lstm` (optional `[dl]` extra): TensorFlow/Keras `LSTM` sequence model with residual quantile intervals.
- **Secret Hygiene**: NREL API credentials are loaded exclusively from environment variables / `.env` (never hardcoded).

---

## Project Structure

```text
├── .github/workflows/ci.yml        # GitHub Actions CI (Ruff + Pytest + CLI smoke test)
├── notebooks/
│   └── solar_energy_forecasting.ipynb  # Scrubbed exploratory notebook
├── src/solar_forecast/
│   ├── api/app.py                  # FastAPI REST service (/health, /ready, /model/info, /predict)
│   ├── dashboard/app.py            # Interactive Streamlit & Plotly dashboard
│   ├── data/
│   │   ├── downloader.py           # NREL NSRDB API client with retries & env credentials
│   │   ├── loader.py               # ZIP/CSV/NREL header-aware data loader
│   │   ├── preprocessing.py        # Hourly alignment, validation, strict chronological split
│   │   └── synthetic.py            # Physics-inspired synthetic solar dataset generator
│   ├── features/engineering.py     # Cyclical time, causal lags, rolling means, clearness index
│   ├── inference/predictor.py      # Multi-horizon predictor with P10–P90 confidence intervals
│   ├── models/
│   │   ├── base.py                 # BaseForecaster ABC & ModelBundle persistence
│   │   ├── gbm.py                  # QuantileGBMForecaster (P10/P50/P90)
│   │   └── lstm.py                 # Optional Keras LSTMForecaster
│   ├── training/pipeline.py        # Leak-free training, evaluation & artifact export
│   ├── cli.py                      # Unified `solar-forecast` CLI
│   └── config.py                   # Environment-driven configuration
├── tests/                          # Unit and integration tests
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

### 1. Installation

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[all]"
```

Or install core dependencies without extras:

```bash
pip install -e .
```

### 2. Run the End-to-End Demo (No API Key Needed)

Generates synthetic hourly solar data, trains a leak-free `QuantileGBMForecaster`, evaluates held-out metrics, saves the bundle to `artifacts/latest`, and outputs a 24-hour forecast:

```bash
python -m solar_forecast demo --days 120 --horizon 24
```

### 3. Download Real NREL NSRDB Data & Train

Copy `.env.example` to `.env` and configure your NREL developer key:

```bash
cp .env.example .env
# Edit .env with NREL_API_KEY and NREL_EMAIL
```

Download and train:

```bash
python -m solar_forecast download --output data/raw
python -m solar_forecast train --input data/raw --output artifacts/latest --model gbm
```

To train the optional Keras LSTM backend (requires `pip install -e ".[dl]"`):

```bash
python -m solar_forecast train --input data/raw --output artifacts/latest --model lstm
```

### 4. Serve the REST API & Dashboard

Start the FastAPI service:

```bash
python -m solar_forecast serve --host 0.0.0.0 --port 8000
```

Endpoints:
- `GET /health` — liveness probe
- `GET /ready` — readiness probe (verifies loaded `ModelBundle`)
- `GET /model/info` — model metadata, feature schema, and held-out test metrics
- `POST /predict` — multi-horizon forecast (`1..48` hours) with `P10`/`P50`/`P90` bounds

Launch the Streamlit dashboard:

```bash
python -m solar_forecast dashboard --port 8501
```

---

## Docker Deployment

Train or mount an artifact directory under `./artifacts/latest`, then start both API and dashboard:

```bash
docker compose up --build
```

- API docs (Swagger UI): `http://localhost:8000/docs`
- Dashboard: `http://localhost:8501`

---

## Running Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
# or with pytest:
pytest -v
```

---

## License

MIT License — see [LICENSE](LICENSE).
