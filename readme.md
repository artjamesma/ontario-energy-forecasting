# ⚡ Ontario Electricity Demand Forecasting System

## 📌 Overview
This project builds an end-to-end machine learning system for forecasting electricity demand in Ontario using historical time-series data.

It combines:
- Time-series feature engineering
- Machine learning models
- Multi-step forecasting
- Scenario simulation
- Interactive dashboard (Streamlit)

---

## 🚀 Features

- 📊 Forecast next 24–168 hours of electricity demand  
- 🤖 Model comparison (Random Forest, XGBoost, Linear Regression)  
- 📈 Evaluation metrics (MAE, RMSE, MAPE)  
- ⚠️ Peak demand risk classification  
- 🎛️ Scenario simulation (weekday peak, weekend low, seasonal demand)  
- 📉 Residual/error analysis  
- 📥 Downloadable forecasts  

---

## 🧠 Methodology

### Data Processing
- Combined date + hour into datetime
- Sorted time-series data
- Handled missing values

### Feature Engineering
- Lag features: 1, 24, 48, 168 hours
- Rolling means: 24, 48, 168 hours
- Rolling standard deviations
- Time features: hour, day, month, weekend

### Models
- Random Forest
- XGBoost
- Linear Regression (baseline)

### Evaluation Metrics
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- MAPE (Mean Absolute Percentage Error)

---

## 📊 Results

| Model | MAE | RMSE |
|------|-----|------|
| Random Forest | ~184k | ~252k |
| XGBoost | ~180–190k | ~250k |
| Linear Regression | ~365k | ~467k |

---

## 🖥️ Run the App

```bash
pip install -r requirements.txt
streamlit run app.py
