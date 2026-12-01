"""
Streamlit dashboard for the Store Item Demand Forecasting project.

Run with:  streamlit run dashboard/app.py

Preferred data (real numbers, matches the README):
  data/raw/train.csv + data/processed/submission.csv
  — produced by scripts/generate_synthetic_data.py + notebooks 01-04, using
  the real Kaggle competition data (not tracked in this repo, see README).

Fallback data (used automatically if the above aren't present — e.g. on a
public deploy like Streamlit Community Cloud, which only has what's
committed to the repo):
  data/demo/train.csv.gz + data/demo/submission.csv
  — synthetic data with the same structure (10 stores x 50 items), with a
  LightGBM forecast trained via the same scripts/features.py pipeline used
  in notebooks/04_model_lightgbm.ipynb. Values will NOT match the README.
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Demand Forecasting Dashboard", layout="wide")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@st.cache_data
def load_data():
    real_history = DATA_DIR / "raw" / "train.csv"
    real_forecast = DATA_DIR / "processed" / "submission.csv"
    demo_history = DATA_DIR / "demo" / "train.csv.gz"
    demo_forecast = DATA_DIR / "demo" / "submission.csv"

    if real_history.exists():
        history_path, demo_mode = real_history, False
    else:
        history_path, demo_mode = demo_history, True

    forecast_path = real_forecast if real_forecast.exists() else demo_forecast

    history = pd.read_csv(history_path, parse_dates=["date"])
    forecast = (pd.read_csv(forecast_path, parse_dates=["date"])
                if forecast_path.exists() else None)
    return history, forecast, demo_mode


def main():
    st.title("📈 Store Item Demand Forecasting")
    st.caption(
        "LightGBM forecast for Q1 2018, with 2013–2017 history for context. "
        "See notebooks/04_model_lightgbm.ipynb and notebooks/05_model_comparison.ipynb "
        "for how this model was chosen."
    )

    history, forecast, demo_mode = load_data()

    if demo_mode:
        st.info(
            "🔧 Running on synthetic demo data (same structure as the real "
            "dataset — 10 stores x 50 items — but not the real Kaggle sales "
            "numbers). See the README for results on the real data.",
            icon="ℹ️",
        )

    if forecast is None:
        st.warning(
            "No forecast found. Run notebooks/04_model_lightgbm.ipynb "
            "(real data) or scripts/generate_synthetic_data.py (demo data) first."
        )
        return

    stores = sorted(history["store"].unique())
    items = sorted(history["item"].unique())

    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        store = st.selectbox("Store", stores, index=0)
    with col2:
        item = st.selectbox("Item", items, index=0)
    with col3:
        history_months = st.slider("Months of history to show", 1, 24, 6)

    hist_series = (
        history[(history["store"] == store) & (history["item"] == item)]
        .sort_values("date")
    )
    forecast_series = (
        forecast[(forecast["store"] == store) & (forecast["item"] == item)]
        .sort_values("date")
    )

    cutoff = hist_series["date"].max() - pd.DateOffset(months=history_months)
    hist_plot = hist_series[hist_series["date"] >= cutoff]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hist_plot["date"], y=hist_plot["sales"],
        mode="lines", name="Historical sales", line=dict(color="#4C72B0"),
    ))
    fig.add_trace(go.Scatter(
        x=forecast_series["date"], y=forecast_series["sales"],
        mode="lines", name="Forecast (Q1 2018)", line=dict(color="#C44E52", dash="dash"),
    ))
    fig.update_layout(
        title=f"Store {store}, Item {item}",
        xaxis_title="Date", yaxis_title="Units sold",
        hovermode="x unified", height=450,
    )
    st.plotly_chart(fig, use_container_width=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Avg. daily sales (history)", f"{hist_series['sales'].mean():.1f}")
    m2.metric("Avg. forecast (Q1 2018)", f"{forecast_series['sales'].mean():.1f}")
    change = (forecast_series["sales"].mean() / hist_series["sales"].tail(90).mean() - 1) * 100
    m3.metric("vs. last 90 days", f"{change:+.1f}%")

    with st.expander("Forecast data"):
        st.dataframe(forecast_series[["date", "sales"]], use_container_width=True)


if __name__ == "__main__":
    main()
