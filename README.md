# EV Charging Demand Forecasting and Congestion-Aware Load Balancing

This project forecasts EV charging demand across multiple charging stations and identifies stations that may become congested. It combines multi-horizon demand prediction with a simple load-balancing recommendation system to suggest alternate stations when predicted demand is high.

## Project Overview

The system predicts future charging demand for each station at three horizons:

- `t+1h`: next 1 hour
- `t+3h`: next 3 hours
- `t+6h`: next 6 hours

Using historical station usage, capacity, time-based features, lag features, and rolling demand trends, the project compares classical ML and deep learning models on the same forecasting task.

## Models Compared

- Linear Regression
- XGBoost
- LSTM
- GRU
- Temporal CNN
- Transformer

XGBoost achieved the best `t+1h` result with an MAE of `0.245`.

## Metrics Used

- MAE
- RMSE
- Training time
- Inference time
- Load ratio
- Queue pressure
- Congestion level

MAPE was also calculated during experimentation, but it is not emphasized because EV demand contains many zero-demand hours, which makes percentage error misleading.

## Workflow

1. Load raw EV charging session data.
2. Convert session-level data into hourly station-level demand.
3. Add time, lag, rolling, utilization, and station features.
4. Create multi-horizon targets for `1h`, `3h`, and `6h` forecasting.
5. Train and compare six forecasting models.
6. Use predicted demand and station capacity to detect congestion.
7. Recommend alternate stations based on lower expected load and distance.
8. Display results using Streamlit and expose reports through FastAPI.

