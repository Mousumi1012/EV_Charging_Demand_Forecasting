from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"

st.set_page_config(
    page_title="EV Charging Demand Forecasting",
    layout="wide"
)

st.title("EV Charging Demand Forecasting and Load Balancing")

congestion_path = REPORTS_DIR / "congestion_predictions.csv"
recommendation_path = REPORTS_DIR / "station_recommendations.csv"
comparison_path = REPORTS_DIR / "model_comparison.csv"
baseline_path = REPORTS_DIR / "baseline_results.csv"

if not congestion_path.exists():
    st.error("Missing reports/congestion_predictions.csv. Run 05_congestion_recommender.ipynb first.")
    st.stop()

congestion_df = pd.read_csv(congestion_path)
congestion_df["timestamp"] = pd.to_datetime(congestion_df["timestamp"])

recommendations_df = pd.read_csv(recommendation_path) if recommendation_path.exists() else pd.DataFrame()

if comparison_path.exists():
    comparison_df = pd.read_csv(comparison_path)
elif baseline_path.exists():
    comparison_df = pd.read_csv(baseline_path)
else:
    comparison_df = pd.DataFrame()

st.sidebar.header("Controls")

horizon = st.sidebar.selectbox(
    "Forecast Horizon",
    options=[1, 3, 6],
    format_func=lambda x: f"Next {x} hour(s)"
)

stations = sorted(congestion_df["station_id"].dropna().unique())
selected_station = st.sidebar.selectbox("Station", stations)

latest_timestamp = congestion_df["timestamp"].max()
latest_df = congestion_df[congestion_df["timestamp"] == latest_timestamp].copy()

station_df = congestion_df[congestion_df["station_id"] == selected_station].copy()

pred_col = f"pred_demand_{horizon}h"
load_col = f"load_ratio_{horizon}h"
congestion_col = f"congestion_{horizon}h"
queue_col = f"queue_pressure_{horizon}h"

latest_station = latest_df[latest_df["station_id"] == selected_station].iloc[0]

col1, col2, col3, col4 = st.columns(4)

col1.metric("Predicted Demand", round(latest_station[pred_col], 2))
col2.metric("Capacity", round(latest_station["capacity"], 2))
col3.metric("Load Ratio", round(latest_station[load_col], 2))
col4.metric("Congestion", latest_station[congestion_col])

st.subheader("Station Forecast View")

fig = px.line(
    station_df.tail(200),
    x="timestamp",
    y=pred_col,
    title=f"Predicted Demand for {selected_station}: t+{horizon}h",
    labels={pred_col: "Predicted Demand", "timestamp": "Time"}
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Current Congestion Alerts")

alert_cols = ["station_id", pred_col, "capacity", load_col, queue_col, congestion_col]
alerts = latest_df[alert_cols].sort_values(load_col, ascending=False)

st.dataframe(alerts, use_container_width=True)

fig2 = px.bar(
    alerts.head(20),
    x="station_id",
    y=load_col,
    color=congestion_col,
    title=f"Top Station Load Ratios: t+{horizon}h"
)
st.plotly_chart(fig2, use_container_width=True)

st.subheader("Alternate Station Recommendations")

if recommendations_df.empty:
    st.warning("Missing station_recommendations.csv. Run recommendation step first.")
else:
    st.dataframe(recommendations_df, use_container_width=True)

st.subheader("Model Comparison")

if comparison_df.empty:
    st.warning("No model comparison file found.")
else:
    metric = st.selectbox("Metric", ["MAE", "RMSE", "MAPE"])
    fig3 = px.bar(
        comparison_df,
        x="model",
        y=metric,
        color="horizon",
        barmode="group",
        title=f"Model Comparison by {metric}"
    )
    st.plotly_chart(fig3, use_container_width=True)
    st.dataframe(comparison_df, use_container_width=True)