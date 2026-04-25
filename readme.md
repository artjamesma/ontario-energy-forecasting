# Ontario Electricity Demand Forecasting System

## Overview
This project builds a machine learning system to forecast electricity demand in Ontario using time-series data.

## Features
- Time-series feature engineering (lags, rolling windows)
- Multiple models (Random Forest, XGBoost, Linear Regression)
- Model comparison (MAE, RMSE, MAPE)
- Multi-step forecasting (24–168 hours)
- Scenario simulation (peak, weekend, seasonal)
- Interactive dashboard using Streamlit

## Dataset
Ontario hourly electricity demand dataset.

## Results
- Random Forest MAE: ~184k
- XGBoost MAE: ~180–190k
- Linear Regression MAE: ~365k

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py