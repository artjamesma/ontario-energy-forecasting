import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import xgboost as xgb


st.set_page_config(
    page_title="Ontario Energy Demand Forecast",
    layout="wide"
)

st.title("Ontario Electricity Demand Forecasting System")
st.caption(
    "End-to-end machine learning dashboard for short-term electricity demand forecasting, "
    "scenario simulation, model evaluation, and decision support."
)

# -----------------------------
# Sidebar controls
# -----------------------------
st.sidebar.header("Controls")

model_choice = st.sidebar.selectbox(
    "Choose Model",
    ["Random Forest", "XGBoost", "Linear Regression"]
)

forecast_horizon = st.sidebar.selectbox(
    "Forecast Horizon",
    [24, 48, 72, 168],
    index=0
)

test_size = st.sidebar.slider(
    "Test Set Size (%)",
    min_value=10,
    max_value=40,
    value=20,
    step=5
)

show_raw_data = st.sidebar.checkbox("Show Raw Data", value=False)
show_processed_data = st.sidebar.checkbox("Show Processed Data", value=False)

file = st.file_uploader("Upload Ontario electricity demand CSV", type=["csv"])


# -----------------------------
# Helper functions
# -----------------------------
def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def get_model(model_name):
    if model_name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=150,
            random_state=42,
            n_jobs=-1
        )

    if model_name == "XGBoost":
        return xgb.XGBRegressor(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.9,
            gamma=0.1,
            reg_alpha=0.1,
            reg_lambda=1,
            random_state=42
        )

    return LinearRegression()


def create_features(df):
    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])
    df["datetime"] = df["date"] + pd.to_timedelta(df["hour"] - 1, unit="h")

    df = df.rename(columns={
        "hourly_demand": "demand",
        "hourly_average_price": "price",
    })

    df = df.sort_values("datetime")

    df["hour"] = df["datetime"].dt.hour
    df["dayofweek"] = df["datetime"].dt.dayofweek
    df["month"] = df["datetime"].dt.month
    df["year"] = df["datetime"].dt.year
    df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)

    df["lag_1"] = df["demand"].shift(1)
    df["lag_24"] = df["demand"].shift(24)
    df["lag_48"] = df["demand"].shift(48)
    df["lag_168"] = df["demand"].shift(168)

    df["rolling_24"] = df["demand"].rolling(24).mean()
    df["rolling_48"] = df["demand"].rolling(48).mean()
    df["rolling_168"] = df["demand"].rolling(168).mean()

    df["rolling_std_24"] = df["demand"].rolling(24).std()
    df["rolling_std_168"] = df["demand"].rolling(168).std()

    return df.dropna()


def demand_risk_label(value, history):
    q75 = history["demand"].quantile(0.75)
    q90 = history["demand"].quantile(0.90)

    if value >= q90:
        return "Peak-risk demand"
    elif value >= q75:
        return "Elevated demand"
    else:
        return "Normal demand"


def generate_future_forecast(model, df, features, horizon):
    future_rows = []
    history = df.copy()

    for _ in range(horizon):
        next_time = history["datetime"].iloc[-1] + pd.Timedelta(hours=1)

        new_row = {
            "datetime": next_time,
            "hour": next_time.hour,
            "dayofweek": next_time.dayofweek,
            "month": next_time.month,
            "year": next_time.year,
            "is_weekend": int(next_time.dayofweek in [5, 6]),

            "lag_1": history["demand"].iloc[-1],
            "lag_24": history["demand"].iloc[-24],
            "lag_48": history["demand"].iloc[-48],
            "lag_168": history["demand"].iloc[-168],

            "rolling_24": history["demand"].tail(24).mean(),
            "rolling_48": history["demand"].tail(48).mean(),
            "rolling_168": history["demand"].tail(168).mean(),

            "rolling_std_24": history["demand"].tail(24).std(),
            "rolling_std_168": history["demand"].tail(168).std(),
        }

        X_future = pd.DataFrame([new_row])[features]
        forecast = model.predict(X_future)[0]

        new_row["forecasted_demand"] = forecast
        new_row["demand"] = forecast
        new_row["risk_label"] = demand_risk_label(forecast, df)

        future_rows.append(new_row)
        history = pd.concat([history, pd.DataFrame([new_row])], ignore_index=True)

    return pd.DataFrame(future_rows)


# -----------------------------
# Main app
# -----------------------------
if file is not None:
    raw_df = pd.read_csv(file)

    required_columns = {"date", "hour", "hourly_demand", "hourly_average_price"}

    if not required_columns.issubset(raw_df.columns):
        st.error("Your CSV must contain: date, hour, hourly_demand, hourly_average_price")
        st.stop()

    if show_raw_data:
        st.subheader("Raw Data Preview")
        st.dataframe(raw_df.head(), use_container_width=True)

    df = create_features(raw_df)

    if show_processed_data:
        st.subheader("Processed Data Preview")
        st.dataframe(df.head(), use_container_width=True)

    features = [
        "hour",
        "dayofweek",
        "month",
        "year",
        "is_weekend",
        "lag_1",
        "lag_24",
        "lag_48",
        "lag_168",
        "rolling_24",
        "rolling_48",
        "rolling_168",
        "rolling_std_24",
        "rolling_std_168",
    ]

    split_index = int(len(df) * (1 - test_size / 100))

    train = df.iloc[:split_index]
    test = df.iloc[split_index:]

    X_train = train[features]
    y_train = train["demand"]

    X_test = test[features]
    y_test = test["demand"]

    with st.spinner(f"Training {model_choice} model..."):
        model = get_model(model_choice)
        model.fit(X_train, y_train)

    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mape = mean_absolute_percentage_error(y_test, preds)

    avg_demand = df["demand"].mean()
    mae_percent = (mae / avg_demand) * 100

    results = test.copy()
    results["prediction"] = preds
    results["error"] = results["demand"] - results["prediction"]
    results["abs_error"] = abs(results["error"])

    future_df = generate_future_forecast(model, df, features, forecast_horizon)

    latest_demand = df["demand"].iloc[-1]
    next_hour_forecast = future_df["forecasted_demand"].iloc[0]
    avg_forecast = future_df["forecasted_demand"].mean()
    peak_forecast = future_df["forecasted_demand"].max()
    peak_row = future_df.loc[future_df["forecasted_demand"].idxmax()]

    st.markdown("## Executive Forecast Summary")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Latest Observed Demand", f"{latest_demand:,.0f}")
    k2.metric("Next-Hour Forecast", f"{next_hour_forecast:,.0f}")
    k3.metric(f"{forecast_horizon}-Hour Avg Forecast", f"{avg_forecast:,.0f}")
    k4.metric(f"{forecast_horizon}-Hour Peak Forecast", f"{peak_forecast:,.0f}")

    with st.expander("What do these values mean?"):
        st.write(
            """
            - **Latest Observed Demand**: Most recent electricity demand in the uploaded dataset.
            - **Next-Hour Forecast**: Model prediction for the next hour after the last observed timestamp.
            - **Average Forecast**: Average predicted demand over the selected forecast horizon.
            - **Peak Forecast**: Highest predicted demand over the selected forecast horizon.
            """
        )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Single Forecast",
        "Saved Model Evaluation",
        "Future Forecast",
        "Prediction Logs",
        "Methodology"
    ])

    # -----------------------------
    # Tab 1: Single Forecast Simulator
    # -----------------------------
    with tab1:
        st.subheader("Single Energy Demand Prediction")
        st.write("Use custom values or quick presets to simulate demand under different operating conditions.")

        latest = df.iloc[-1]

        c1, c2, c3, c4, c5 = st.columns(5)

        if "scenario" not in st.session_state:
            st.session_state.scenario = "latest"

        if c1.button("Use Latest Values"):
            st.session_state.scenario = "latest"

        if c2.button("Weekday Morning Peak"):
            st.session_state.scenario = "weekday_morning"

        if c3.button("Weekend Low Demand"):
            st.session_state.scenario = "weekend_low"

        if c4.button("Summer High Load"):
            st.session_state.scenario = "summer_high"

        if c5.button("Winter Evening Peak"):
            st.session_state.scenario = "winter_peak"

        scenario = st.session_state.scenario

        defaults = {
            "hour": int(latest["hour"]),
            "dayofweek": int(latest["dayofweek"]),
            "month": int(latest["month"]),
            "year": int(latest["year"]),
            "is_weekend": int(latest["is_weekend"]),
            "lag_1": float(latest["lag_1"]),
            "lag_24": float(latest["lag_24"]),
            "lag_48": float(latest["lag_48"]),
            "lag_168": float(latest["lag_168"]),
            "rolling_24": float(latest["rolling_24"]),
            "rolling_48": float(latest["rolling_48"]),
            "rolling_168": float(latest["rolling_168"]),
            "rolling_std_24": float(latest["rolling_std_24"]),
            "rolling_std_168": float(latest["rolling_std_168"]),
        }

        if scenario == "weekday_morning":
            defaults.update({
                "hour": 8,
                "dayofweek": 2,
                "month": 10,
                "is_weekend": 0,
                "lag_1": float(df["demand"].quantile(0.75)),
                "lag_24": float(df["demand"].quantile(0.75)),
                "lag_48": float(df["demand"].quantile(0.70)),
                "rolling_24": float(df["demand"].quantile(0.75)),
            })

        elif scenario == "weekend_low":
            defaults.update({
                "hour": 3,
                "dayofweek": 6,
                "month": 4,
                "is_weekend": 1,
                "lag_1": float(df["demand"].quantile(0.25)),
                "lag_24": float(df["demand"].quantile(0.25)),
                "lag_48": float(df["demand"].quantile(0.30)),
                "rolling_24": float(df["demand"].quantile(0.25)),
            })

        elif scenario == "summer_high":
            defaults.update({
                "hour": 16,
                "dayofweek": 2,
                "month": 7,
                "is_weekend": 0,
                "lag_1": float(df["demand"].quantile(0.90)),
                "lag_24": float(df["demand"].quantile(0.90)),
                "lag_48": float(df["demand"].quantile(0.85)),
                "rolling_24": float(df["demand"].quantile(0.90)),
            })

        elif scenario == "winter_peak":
            defaults.update({
                "hour": 19,
                "dayofweek": 2,
                "month": 1,
                "is_weekend": 0,
                "lag_1": float(df["demand"].quantile(0.85)),
                "lag_24": float(df["demand"].quantile(0.85)),
                "lag_48": float(df["demand"].quantile(0.80)),
                "rolling_24": float(df["demand"].quantile(0.85)),
            })

        st.caption(f"Current preset: {scenario}")

        left, right = st.columns(2)

        with left:
            hour = st.number_input("Hour", min_value=0, max_value=23, value=defaults["hour"])
            dayofweek = st.number_input("Day of Week (0=Mon, 6=Sun)", min_value=0, max_value=6, value=defaults["dayofweek"])
            month = st.number_input("Month", min_value=1, max_value=12, value=defaults["month"])
            year = st.number_input("Year", min_value=2000, max_value=2035, value=defaults["year"])
            is_weekend = st.selectbox("Is Weekend", [0, 1], index=defaults["is_weekend"])

        with right:
            lag_1 = st.number_input("Lag 1", value=defaults["lag_1"])
            lag_24 = st.number_input("Lag 24", value=defaults["lag_24"])
            lag_48 = st.number_input("Lag 48", value=defaults["lag_48"])
            lag_168 = st.number_input("Lag 168", value=defaults["lag_168"])
            rolling_24 = st.number_input("Rolling Mean 24", value=defaults["rolling_24"])
            rolling_48 = st.number_input("Rolling Mean 48", value=defaults["rolling_48"])
            rolling_168 = st.number_input("Rolling Mean 168", value=defaults["rolling_168"])
            rolling_std_24 = st.number_input("Rolling Std 24", value=defaults["rolling_std_24"])
            rolling_std_168 = st.number_input("Rolling Std 168", value=defaults["rolling_std_168"])

        if st.button("Get Forecast"):
            input_data = pd.DataFrame([{
                "hour": hour,
                "dayofweek": dayofweek,
                "month": month,
                "year": year,
                "is_weekend": is_weekend,
                "lag_1": lag_1,
                "lag_24": lag_24,
                "lag_48": lag_48,
                "lag_168": lag_168,
                "rolling_24": rolling_24,
                "rolling_48": rolling_48,
                "rolling_168": rolling_168,
                "rolling_std_24": rolling_std_24,
                "rolling_std_168": rolling_std_168,
            }])[features]

            single_pred = model.predict(input_data)[0]
            risk = demand_risk_label(single_pred, df)

            st.success(f"Predicted Demand: {single_pred:,.0f}")
            st.info(f"Demand Risk Label: {risk}")

            log_row = {
                "model": model_choice,
                "predicted_demand": single_pred,
                "risk_label": risk,
                "hour": hour,
                "dayofweek": dayofweek,
                "month": month,
                "year": year,
            }

            if "prediction_logs" not in st.session_state:
                st.session_state.prediction_logs = []

            st.session_state.prediction_logs.append(log_row)

    # -----------------------------
    # Tab 2: Saved Model Evaluation
    # -----------------------------
    with tab2:
        st.subheader("Saved Model Evaluation")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Selected Model", model_choice)
        m2.metric("MAE", f"{mae:,.0f}")
        m3.metric("RMSE", f"{rmse:,.0f}")
        m4.metric("MAPE", f"{mape:.2f}%")

        m5, m6, m7 = st.columns(3)
        m5.metric("Average Demand", f"{avg_demand:,.0f}")
        m6.metric("MAE as % of Avg Demand", f"{mae_percent:.2f}%")
        m7.metric("Test Period", f"{test['datetime'].min().date()} to {test['datetime'].max().date()}")

        st.subheader("Model Comparison")

        comparison_rows = []

        for name in ["Random Forest", "XGBoost", "Linear Regression"]:
            with st.spinner(f"Training {name} for comparison..."):
                temp_model = get_model(name)
                temp_model.fit(X_train, y_train)
                temp_preds = temp_model.predict(X_test)

            comparison_rows.append({
                "Model": name,
                "MAE": mean_absolute_error(y_test, temp_preds),
                "RMSE": np.sqrt(mean_squared_error(y_test, temp_preds)),
                "MAPE (%)": mean_absolute_percentage_error(y_test, temp_preds)
            })

        comparison_df = pd.DataFrame(comparison_rows).sort_values("MAE")

        st.dataframe(comparison_df, use_container_width=True)
        st.success(f"Best model based on MAE: {comparison_df.iloc[0]['Model']}")

        fig_comp = px.bar(
            comparison_df,
            x="Model",
            y="MAE",
            title="Model Comparison by MAE",
            text_auto=True
        )
        st.plotly_chart(fig_comp, use_container_width=True)

        st.subheader("Actual vs Predicted Demand")

        plot_df = results[["datetime", "demand", "prediction"]].melt(
            id_vars="datetime",
            value_vars=["demand", "prediction"],
            var_name="Series",
            value_name="Demand"
        )

        fig = px.line(
            plot_df,
            x="datetime",
            y="Demand",
            color="Series",
            title="Actual vs Predicted Ontario Electricity Demand"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Prediction Error Over Time")

        fig_error = px.line(
            results,
            x="datetime",
            y="error",
            title="Prediction Error Over Time"
        )

        st.plotly_chart(fig_error, use_container_width=True)

        st.subheader("Residual Distribution")

        fig_hist = px.histogram(
            results,
            x="error",
            nbins=60,
            title="Distribution of Prediction Errors"
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        st.subheader("Feature Importance")

        if model_choice != "Linear Regression":
            importance_df = pd.DataFrame({
                "Feature": features,
                "Importance": model.feature_importances_
            }).sort_values("Importance", ascending=False)

            st.dataframe(importance_df, use_container_width=True)

            fig_imp = px.bar(
                importance_df,
                x="Importance",
                y="Feature",
                orientation="h",
                title="Feature Importance"
            )

            fig_imp.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_imp, use_container_width=True)

        else:
            coef_df = pd.DataFrame({
                "Feature": features,
                "Coefficient": model.coef_
            }).sort_values("Coefficient", ascending=False)

            st.dataframe(coef_df, use_container_width=True)

    # -----------------------------
    # Tab 3: Future Forecast
    # -----------------------------
    with tab3:
        st.subheader(f"Next {forecast_horizon}-Hour Forecast")

        c1, c2, c3 = st.columns(3)
        c1.metric("Peak Forecast Demand", f"{peak_row['forecasted_demand']:,.0f}")
        c2.metric("Peak Forecast Time", str(peak_row["datetime"]))
        c3.metric("Peak Risk Label", peak_row["risk_label"])

        risk_summary = future_df["risk_label"].value_counts().reset_index()
        risk_summary.columns = ["Risk Label", "Count"]

        st.subheader("Forecast Risk Summary")
        st.dataframe(risk_summary, use_container_width=True)

        st.dataframe(
            future_df[["datetime", "forecasted_demand", "risk_label"]],
            use_container_width=True
        )

        fig_forecast = px.line(
            future_df,
            x="datetime",
            y="forecasted_demand",
            markers=True,
            title=f"Next {forecast_horizon}-Hour Demand Forecast"
        )

        st.plotly_chart(fig_forecast, use_container_width=True)

        fig_risk = px.bar(
            risk_summary,
            x="Risk Label",
            y="Count",
            title="Forecast Risk Category Counts"
        )

        st.plotly_chart(fig_risk, use_container_width=True)

    # -----------------------------
    # Tab 4: Prediction Logs
    # -----------------------------
    with tab4:
        st.subheader("Prediction Logs")

        if "prediction_logs" in st.session_state and len(st.session_state.prediction_logs) > 0:
            logs_df = pd.DataFrame(st.session_state.prediction_logs)
            st.dataframe(logs_df, use_container_width=True)

            logs_csv = logs_df.to_csv(index=False)

            st.download_button(
                label="Download Prediction Logs",
                data=logs_csv,
                file_name="prediction_logs.csv",
                mime="text/csv"
            )
        else:
            st.info("No single-forecast predictions have been logged yet.")

    # -----------------------------
    # Tab 5: Methodology
    # -----------------------------
    with tab5:
        st.subheader("Methodology")

        st.markdown(
            """
            ### Project Target
            This system forecasts short-term electricity demand for operational grid decision-making.

            ### Data
            The model uses hourly Ontario electricity demand data with date, hour, demand, and average price columns.

            ### Feature Engineering
            The system creates:
            - Hour, day-of-week, month, year, and weekend indicators
            - Lag features: 1 hour, 24 hours, 48 hours, and 168 hours
            - Rolling mean features: 24, 48, and 168 hours
            - Rolling standard deviation features: 24 and 168 hours

            ### Models
            The dashboard compares:
            - Random Forest
            - XGBoost
            - Linear Regression

            ### Evaluation Metrics
            - MAE: Mean Absolute Error
            - RMSE: Root Mean Squared Error
            - MAPE: Mean Absolute Percentage Error

            ### Forecasting Logic
            The future forecast is generated recursively. Each predicted value becomes part of the history used to forecast the next hour.

            ### Decision Support
            Forecasts are assigned a risk label:
            - Normal demand
            - Elevated demand
            - Peak-risk demand
            """
        )

    # -----------------------------
    # Downloads
    # -----------------------------
    st.markdown("---")
    st.subheader("Download Results")

    forecast_csv = future_df[["datetime", "forecasted_demand", "risk_label"]].to_csv(index=False)
    results_csv = results[["datetime", "demand", "prediction", "error", "abs_error"]].to_csv(index=False)

    d1, d2 = st.columns(2)

    d1.download_button(
        label="Download Forecast CSV",
        data=forecast_csv,
        file_name="forecast_results.csv",
        mime="text/csv"
    )

    d2.download_button(
        label="Download Evaluation Results CSV",
        data=results_csv,
        file_name="evaluation_results.csv",
        mime="text/csv"
    )

else:
    st.info("Upload your Ontario electricity demand CSV file to begin.")