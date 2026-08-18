from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"

app = FastAPI(
    title="EV Charging Demand Forecasting API",
    description="Forecast, congestion, recommendation, and model report API",
    version="1.0"
)

congestion_path = REPORTS_DIR / "congestion_predictions.csv"
recommendation_path = REPORTS_DIR / "station_recommendations.csv"
comparison_path = REPORTS_DIR / "model_comparison.csv"
baseline_path = REPORTS_DIR / "baseline_results.csv"


def load_congestion():
    if not congestion_path.exists():
        raise HTTPException(status_code=404, detail="congestion_predictions.csv not found")
    df = pd.read_csv(congestion_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


@app.get("/")
def home():
    return {
        "message": "EV Charging Demand Forecasting API is running",
        "endpoints": ["/predict", "/congestion", "/recommend_station", "/model_report"]
    }


@app.get("/predict")
def predict(station_id: str, horizon: int = 1):
    if horizon not in [1, 3, 6]:
        raise HTTPException(status_code=400, detail="horizon must be 1, 3, or 6")

    df = load_congestion()
    station_df = df[df["station_id"] == station_id]

    if station_df.empty:
        raise HTTPException(status_code=404, detail="station_id not found")

    latest = station_df.sort_values("timestamp").iloc[-1]

    return {
        "station_id": station_id,
        "timestamp": str(latest["timestamp"]),
        "horizon": f"t+{horizon}h",
        "predicted_demand": float(latest[f"pred_demand_{horizon}h"]),
        "capacity": float(latest["capacity"])
    }


@app.get("/congestion")
def congestion(station_id: str, horizon: int = 1):
    if horizon not in [1, 3, 6]:
        raise HTTPException(status_code=400, detail="horizon must be 1, 3, or 6")

    df = load_congestion()
    station_df = df[df["station_id"] == station_id]

    if station_df.empty:
        raise HTTPException(status_code=404, detail="station_id not found")

    latest = station_df.sort_values("timestamp").iloc[-1]

    return {
        "station_id": station_id,
        "timestamp": str(latest["timestamp"]),
        "horizon": f"t+{horizon}h",
        "predicted_demand": float(latest[f"pred_demand_{horizon}h"]),
        "capacity": float(latest["capacity"]),
        "load_ratio": float(latest[f"load_ratio_{horizon}h"]),
        "queue_pressure": float(latest[f"queue_pressure_{horizon}h"]),
        "congestion_level": latest[f"congestion_{horizon}h"]
    }


@app.get("/recommend_station")
def recommend_station(station_id: str):
    if not recommendation_path.exists():
        raise HTTPException(status_code=404, detail="station_recommendations.csv not found")

    df = pd.read_csv(recommendation_path)
    row = df[df["station_id"] == station_id]

    if row.empty:
        raise HTTPException(status_code=404, detail="station_id not found")

    return row.iloc[0].to_dict()


@app.get("/model_report")
def model_report():
    if comparison_path.exists():
        df = pd.read_csv(comparison_path)
    elif baseline_path.exists():
        df = pd.read_csv(baseline_path)
    else:
        raise HTTPException(status_code=404, detail="No model report file found")

    return df.to_dict(orient="records")

import pandas as pd

df = pd.read_csv("reports/congestion_predictions.csv")
df["station_id"].head()