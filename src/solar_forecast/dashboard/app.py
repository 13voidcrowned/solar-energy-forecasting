"""Production Streamlit dashboard for Solar GHI Forecasting."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

import pandas as pd


def main() -> None:
    """Render the interactive Solar GHI Forecasting dashboard."""
    try:
        import plotly.graph_objects as go
        import streamlit as st
    except ImportError as exc:
        raise ImportError(
            "Streamlit and Plotly are required for the dashboard. "
            "Install them with: pip install -e '.[dashboard]'"
        ) from exc

    from solar_forecast.data.synthetic import generate_synthetic_solar_data
    from solar_forecast.inference import SolarPredictor

    st.set_page_config(
        page_title="Solar GHI Forecasting",
        page_icon="☀️",
        layout="wide",
    )

    artifacts_dir = Path(os.getenv("SOLAR_ARTIFACTS_DIR", "artifacts/latest"))

    st.title("Solar Energy (GHI) Forecasting Dashboard")
    st.caption("Multi-horizon Global Horizontal Irradiance forecasting with P10–P90 uncertainty intervals.")

    if not (artifacts_dir / "metadata.json").is_file():
        st.warning(
            f"No trained model bundle found at `{artifacts_dir}`. "
            "Run `solar-forecast demo` or `solar-forecast train` first."
        )
        return

    @st.cache_resource
    def _load_predictor(path_str: str) -> SolarPredictor:
        return SolarPredictor.from_dir(Path(path_str))

    predictor = _load_predictor(str(artifacts_dir))

    with st.sidebar:
        st.header("Forecast Settings")
        input_mode = st.radio(
            "History Source",
            ["Sample Synthetic History", "Upload CSV", "Scenario Simulator"],
        )
        horizon_label = st.selectbox("Forecast Horizon", ["1 hour", "6 hours", "24 hours"], index=2)
        horizon_hours = int(horizon_label.split()[0])
        show_confidence = st.checkbox("Show P10–P90 Confidence Band", value=True)
        st.divider()
        st.caption(f"Model backend: `{predictor.bundle.model.model_type.upper()}`")
        st.caption(f"Lookback window: `{predictor.bundle.lookback_hours}h`")

    history_df: pd.DataFrame | None = None

    if input_mode == "Sample Synthetic History":
        days = st.sidebar.slider("Sample days", min_value=3, max_value=14, value=5)
        history_df = generate_synthetic_solar_data(periods=24 * days, seed=101)
        st.info(f"Loaded {len(history_df)} hourly observations of sample meteorological history.")

    elif input_mode == "Upload CSV":
        uploaded = st.file_uploader(
            "Upload hourly solar CSV (NREL format or columns: timestamp, dhi, dni, ghi, temp, rh, zenith)",
            type=["csv"],
        )
        if uploaded is not None:
            history_df = pd.read_csv(uploaded)
            st.success(f"Uploaded {len(history_df)} rows.")

    else:
        st.subheader("Scenario Parameters (Generates 72h Baseline Context)")
        c1, c2, c3 = st.columns(3)
        latitude = c1.slider("Latitude (deg)", -45.0, 45.0, 22.3)
        seed = c2.number_input("Weather Pattern Seed", min_value=1, max_value=9999, value=42)
        days_ctx = c3.slider("Context Window (hours)", 48, 168, 72, step=24)
        history_df = generate_synthetic_solar_data(
            periods=days_ctx,
            latitude_deg=latitude,
            seed=int(seed),
        )

    tab_forecast, tab_perf = st.tabs(["Forecast Explorer", "Model Evaluation"])

    with tab_forecast:
        if history_df is None:
            st.info("Upload a CSV file to generate a forecast.")
        else:
            try:
                forecasts = predictor.predict(history_df, horizon_hours=horizon_hours)
                forecast_df = pd.DataFrame([asdict(step) for step in forecasts])
                forecast_df["timestamp"] = pd.to_datetime(forecast_df["timestamp"])

                first = forecasts[0]
                peak = max(forecasts, key=lambda x: x.predicted_ghi)
                m1, m2, m3 = st.columns(3)
                m1.metric("Next Hour GHI", f"{first.predicted_ghi:.1f} W/m²")
                m2.metric(f"Peak ({horizon_hours}h) GHI", f"{peak.predicted_ghi:.1f} W/m²")
                m3.metric(
                    "Next Hour P10–P90",
                    f"{first.lower_p10:.0f} – {first.upper_p90:.0f} W/m²",
                )

                recent_hist = history_df.tail(48).copy()
                if "timestamp" in recent_hist.columns:
                    hist_x = pd.to_datetime(recent_hist["timestamp"])
                elif isinstance(recent_hist.index, pd.DatetimeIndex):
                    hist_x = recent_hist.index
                else:
                    hist_x = pd.RangeIndex(len(recent_hist))

                hist_y = recent_hist["ghi"] if "ghi" in recent_hist.columns else recent_hist["GHI"]

                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=hist_x,
                        y=hist_y,
                        mode="lines",
                        name="Historical GHI",
                        line=dict(color="#1f77b4", width=2),
                    )
                )
                if show_confidence:
                    fig.add_trace(
                        go.Scatter(
                            x=pd.concat([forecast_df["timestamp"], forecast_df["timestamp"][::-1]]),
                            y=pd.concat([forecast_df["upper_p90"], forecast_df["lower_p10"][::-1]]),
                            fill="toself",
                            fillcolor="rgba(255, 165, 0, 0.2)",
                            line=dict(color="rgba(255,255,255,0)"),
                            name="P10–P90 Interval",
                        )
                    )
                fig.add_trace(
                    go.Scatter(
                        x=forecast_df["timestamp"],
                        y=forecast_df["predicted_ghi"],
                        mode="lines+markers",
                        name="Forecast GHI (P50)",
                        line=dict(color="#ff7f0e", width=2.5, dash="dash"),
                    )
                )
                fig.update_layout(
                    title=f"Historical & {horizon_hours}-Hour Forecast GHI (W/m²)",
                    xaxis_title="Timestamp",
                    yaxis_title="GHI (W/m²)",
                    hovermode="x unified",
                )
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(forecast_df, use_container_width=True)
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

    with tab_perf:
        metrics = predictor.bundle.metrics
        if metrics:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Test MAE", f"{metrics.get('mae', 0.0):.2f} W/m²")
            c2.metric("Test RMSE", f"{metrics.get('rmse', 0.0):.2f} W/m²")
            c3.metric("Test R²", f"{metrics.get('r2', 0.0):.4f}")
            c4.metric(
                "80% Interval Coverage",
                f"{metrics.get('interval_coverage_80', 0.0) * 100:.1f}%",
            )

        eval_path = artifacts_dir / "eval_predictions.csv"
        if eval_path.is_file():
            eval_df = pd.read_csv(eval_path)
            eval_df["timestamp"] = pd.to_datetime(eval_df["timestamp"])
            fig_eval = go.Figure()
            fig_eval.add_trace(
                go.Scatter(
                    x=eval_df["timestamp"],
                    y=eval_df["actual_ghi"],
                    mode="lines",
                    name="Actual GHI",
                )
            )
            fig_eval.add_trace(
                go.Scatter(
                    x=eval_df["timestamp"],
                    y=eval_df["predicted_ghi"],
                    mode="lines",
                    name="Predicted GHI",
                    line=dict(dash="dot"),
                )
            )
            fig_eval.update_layout(
                title="Held-Out Test Set: Actual vs Predicted GHI",
                xaxis_title="Timestamp",
                yaxis_title="GHI (W/m²)",
            )
            st.plotly_chart(fig_eval, use_container_width=True)
        else:
            st.info("No held-out evaluation snapshot (`eval_predictions.csv`) found in bundle.")


if __name__ == "__main__":
    main()
