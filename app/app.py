import streamlit as st
import pandas as pd
import joblib
import requests

from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo


# --------------------------------
# 1. App Configuration
# --------------------------------

st.set_page_config(
    page_title="Manikganj Weather Predictor",
    page_icon="🌦️",
    layout="centered"
)

project_root = Path(__file__).parent.parent
model_path = project_root / "models" / "experiment_c_model.joblib"

st.title("Manikganj Weather Predictor")

st.write(
    "Select a date to view temperature forecasts "
    "and predict rainfall for Manikganj."
)

st.caption("Location: Manikganj, Bangladesh")


# --------------------------------
# 2. Load Trained Model
# --------------------------------

@st.cache_resource
def load_model():
    return joblib.load(model_path)


try:
    model_bundle = load_model()

    rain_classifier = model_bundle["rain classifier"]
    rain_amount_model = model_bundle["rain_amount_model"]
    feature_names = model_bundle["feature_names"]

except Exception as error:
    st.error(f"Model Loading Error: {error}")
    st.stop()


# --------------------------------
# 3. Fetch Weather Data from API
# --------------------------------

@st.cache_data(ttl=1800)
def fetch_weather_data():

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": 23.85768,
        "longitude": 90.00957,

        "daily": (
            "temperature_2m_mean,"
            "temperature_2m_max,"
            "temperature_2m_min,"
            "precipitation_sum,"
            "relative_humidity_2m_mean,"
            "wind_speed_10m_mean,"
            "pressure_msl_mean,"
            "cloud_cover_mean"
        ),

        "past_days": 7,
        "forecast_days": 16,
        "timezone": "Asia/Dhaka"
    }

    response = requests.get(
        url,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    data = response.json()["daily"]

    weather_df = pd.DataFrame(data)

    weather_df["time"] = pd.to_datetime(
        weather_df["time"]
    )

    weather_df = weather_df.sort_values(
        "time"
    ).reset_index(drop=True)

    return weather_df


# --------------------------------
# 4. Date Selection
# --------------------------------

today = datetime.now(
    ZoneInfo("Asia/Dhaka")
).date()

prediction_date = st.date_input(
    "Select Prediction Date",
    value=today,
    min_value=today,
    max_value=today + timedelta(days=16)
)

predict_button = st.button(
    "Predict Weather",
    type="primary",
    use_container_width=True
)


# --------------------------------
# 5. Run Prediction
# --------------------------------

if predict_button:

    try:

        with st.spinner("Fetching weather data and preparing prediction..."):

            weather_df = fetch_weather_data()

        # Previous day is used for model input
        input_date = prediction_date - timedelta(days=1)

        # --------------------------------
        # 6. Feature Engineering
        # --------------------------------

        weather_df["day"] = weather_df["time"].dt.day
        weather_df["month"] = weather_df["time"].dt.month

        weather_df["dayofweek"] = (
            weather_df["time"].dt.dayofweek
        )

        weather_df["dayofyear"] = (
            weather_df["time"].dt.dayofyear
        )

        # Previous rainfall history
        rainfall_history = weather_df[
            "precipitation_sum"
        ].shift(1)

        # Lag Features
        weather_df["rainfall_lag_1"] = rainfall_history

        weather_df["rainfall_lag_2"] = (
            weather_df["precipitation_sum"].shift(2)
        )

        weather_df["rainfall_lag_3"] = (
            weather_df["precipitation_sum"].shift(3)
        )

        # Rolling Features
        # Same calculation used during model training
        weather_df["rainfall_rolling_3"] = (
            rainfall_history.rolling(window=3).sum()
        )

        weather_df["rainfall_rolling_7"] = (
            rainfall_history.rolling(window=7).sum()
        )

        # --------------------------------
        # 7. Find Required Weather Rows
        # --------------------------------

        input_row = weather_df[
            weather_df["time"].dt.date == input_date
        ]

        target_row = weather_df[
            weather_df["time"].dt.date == prediction_date
        ]

        if input_row.empty or target_row.empty:
            st.error("Weather data is not available for this date.")
            st.stop()

        # Arrange features in exact model order
        x_input = input_row[feature_names]

        if x_input.isnull().any().any():
            st.error(
                "Some required weather features are missing. "
                "Please try another date."
            )
            st.stop()

        # --------------------------------
        # 8. Model Prediction
        # --------------------------------

        rain_class = int(
            rain_classifier.predict(x_input)[0]
        )

        rain_amount = float(
            rain_amount_model.predict(x_input)[0]
        )

        # Combine classifier and regressor
        if rain_class == 1:

            rainfall_prediction = max(rain_amount, 0)
            rain_status = "Rain Expected"

        else:

            rainfall_prediction = 0.0
            rain_status = "No Rain Expected"

        # Class probabilities
        probabilities = rain_classifier.predict_proba(
            x_input
        )[0]

        classes = rain_classifier.classes_

        probability_dict = dict(
            zip(classes, probabilities)
        )

        no_rain_probability = (
            probability_dict.get(0, 0) * 100
        )

        rain_probability = (
            probability_dict.get(1, 0) * 100
        )

        # --------------------------------
        # 9. Temperature Forecast
        # --------------------------------

        temperature = float(
            target_row["temperature_2m_mean"].iloc[0]
        )

        temperature_max = float(
            target_row["temperature_2m_max"].iloc[0]
        )

        temperature_min = float(
            target_row["temperature_2m_min"].iloc[0]
        )

        # --------------------------------
        # 10. Display Results
        # --------------------------------

        st.success("Prediction Completed!")

        st.divider()

        st.subheader(
            f"Weather Forecast: {prediction_date}"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Mean Temperature",
                f"{temperature:.1f} °C"
            )

            st.metric(
                "Minimum Temperature",
                f"{temperature_min:.1f} °C"
            )

        with col2:

            st.metric(
                "Maximum Temperature",
                f"{temperature_max:.1f} °C"
            )

            st.metric(
                "Predicted Rainfall",
                f"{rainfall_prediction:.2f} mm"
            )

        st.divider()

        st.subheader("Rainfall Prediction")

        if rain_class == 1:
            st.warning(rain_status)
        else:
            st.info(rain_status)

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Rain Probability",
                f"{rain_probability:.2f}%"
            )

        with col2:
            st.metric(
                "No Rain Probability",
                f"{no_rain_probability:.2f}%"
            )

        # --------------------------------
        # 11. Technical Details
        # --------------------------------

        with st.expander("View Technical Details"):

            st.subheader("Model Input Features")

            feature_display = x_input.T.copy()
            feature_display.columns = ["Value"]

            st.dataframe(
                feature_display,
                use_container_width=True
            )

            st.subheader("Previous 7 Days Rainfall History")

            history_end_date = input_date - timedelta(days=1)

            last_7_days = weather_df[
                weather_df["time"].dt.date <= history_end_date
            ].tail(7)

            st.dataframe(
                last_7_days[
                    ["time", "precipitation_sum"]
                ].rename(
                    columns={
                        "time": "Date",
                        "precipitation_sum": "Rainfall (mm)"
                    }
                ),
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Model Debug Information")

            st.write("Rain Class Prediction:", rain_class)

            st.write(
                "Raw Rainfall Prediction:",
                f"{rain_amount:.4f} mm"
            )

            st.write(
                "Final Rainfall Prediction:",
                f"{rainfall_prediction:.4f} mm"
            )

        # --------------------------------
        # 12. Information
        # --------------------------------

        st.divider()

        st.caption(
            "Temperature values are Open-Meteo forecasts. "
            "Rainfall is predicted using the Experiment C "
            "machine learning model."
        )

        st.caption(
            "Rainfall prediction uses weather features "
            "from the previous day."
        )

        st.caption(
            "Model: Experiment C | "
            "Location: Manikganj, Bangladesh"
        )

    except requests.RequestException as error:

        st.error(f"Weather API Error: {error}")

    except Exception as error:

        st.error(f"Prediction Error: {error}")