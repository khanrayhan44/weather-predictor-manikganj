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


# --------------------------------
# Automatic Day / Night Theme
# --------------------------------

bd_time = datetime.now(ZoneInfo("Asia/Dhaka"))
current_hour = bd_time.hour


if 6 <= current_hour < 18:

    theme_css = """
    .stApp {
        background:
            radial-gradient(
                circle at 80% 12%,
                rgba(255, 238, 160, 0.45),
                transparent 28%
            ),
            linear-gradient(
                160deg,
                #70C9F5 0%,
                #B9E7FF 55%,
                #F5FAFF 100%
            );
        color: #12304A;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.65);
        padding: 18px;
        border-radius: 16px;
        border: 1px solid rgba(255,255,255,0.8);
    }

    .stButton button {
        background: #1677C8;
        color: white;
        border-radius: 12px;
        border: none;
    }

    /* Sun rays */
    .day-rays {
        position: fixed;
        top: 20px;
        right: 40px;
        width: 220px;
        height: 220px;
        border-radius: 50%;
        background: repeating-conic-gradient(
            from 0deg,
            rgba(255, 244, 180, 0.20) 0deg 8deg,
            transparent 8deg 22deg
        );
        filter: blur(12px);
        z-index: 0;
        pointer-events: none;
    }

    /* Sun */
    .day-sun {
        position: fixed;
        top: 75px;
        right: 110px;
        width: 85px;
        height: 85px;
        border-radius: 50%;
        background: radial-gradient(
            circle,
            #FFFDE7 0%,
            #FFE78A 65%,
            #FFD45C 100%
        );
        box-shadow:
            0 0 35px rgba(255, 221, 100, 0.8),
            0 0 85px rgba(255, 221, 100, 0.45);
        z-index: 0;
        pointer-events: none;
    }

    /* Fluffy clouds */
    .day-cloud {
        position: fixed;
        top: 190px;
        left: 8%;
        width: 130px;
        height: 35px;
        background: rgba(255,255,255,0.88);
        border-radius: 50px;
        box-shadow: 0 8px 25px rgba(55,120,160,0.10);
        z-index: 0;
        pointer-events: none;
    }

    .day-cloud::before,
    .day-cloud::after {
        content: "";
        position: absolute;
        background: rgba(255,255,255,0.94);
        border-radius: 50%;
    }

    .day-cloud::before {
        width: 60px;
        height: 60px;
        top: -28px;
        left: 18px;
    }

    .day-cloud::after {
        width: 75px;
        height: 75px;
        top: -40px;
        right: 15px;
    }

    .day-cloud-two {
        position: fixed;
        top: 320px;
        right: 12%;
        transform: scale(0.75);
        opacity: 0.75;
    }
    """

    sky_decoration = """
    <div class="day-rays"></div>
    <div class="day-sun"></div>
    <div class="day-cloud"></div>
    <div class="day-cloud day-cloud-two"></div>
    """

else:

    theme_css = """
    .stApp {
        background:
            radial-gradient(circle at 80% 12%,
                rgba(255,255,220,0.12) 0%,
                transparent 18%),
            radial-gradient(circle at 20% 20%,
                rgba(100,150,220,0.12) 0%,
                transparent 25%),
            linear-gradient(
                160deg,
                #050D20 0%,
                #0B1B38 50%,
                #172D4F 100%
            );
        color: #F0F5FF;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stMetric"] {
        background: rgba(255,255,255,0.07);
        padding: 18px;
        border-radius: 16px;
        border: 1px solid rgba(255,255,255,0.13);
    }

    .stButton button {
        background: #477FC2;
        color: white;
        border-radius: 12px;
        border: none;
    }

    /* Moon */
    .night-moon {
        position: fixed;
        top: 75px;
        right: 100px;
        width: 75px;
        height: 75px;
        border-radius: 50%;
        background: #FFF6D5;
        box-shadow:
            0 0 25px rgba(255,246,213,0.5),
            0 0 65px rgba(255,246,213,0.2);
        z-index: 0;
        pointer-events: none;
    }

    /* Stars */
    .night-stars {
        position: fixed;
        inset: 0;
        pointer-events: none;
        z-index: 0;
        background-image:
            radial-gradient(2px 2px at 10% 15%, white 98%, transparent),
            radial-gradient(1.5px 1.5px at 25% 35%, white 98%, transparent),
            radial-gradient(2px 2px at 45% 12%, white 98%, transparent),
            radial-gradient(1px 1px at 60% 25%, white 98%, transparent),
            radial-gradient(2px 2px at 75% 40%, white 98%, transparent),
            radial-gradient(1.5px 1.5px at 90% 18%, white 98%, transparent),
            radial-gradient(1px 1px at 35% 65%, white 98%, transparent),
            radial-gradient(2px 2px at 85% 70%, white 98%, transparent);
        opacity: 0.75;
    }
    """

    st.markdown(
        '<div class="night-moon"></div>'
        '<div class="night-stars"></div>',
        unsafe_allow_html=True
    )


st.markdown(
    "<style>" + theme_css + "</style>",
    unsafe_allow_html=True
)

if current_hour >= 6 and current_hour < 18:
    st.markdown(sky_decoration, unsafe_allow_html=True)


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

        # --------------------------------
# Project Team Information
# --------------------------------

st.markdown("---")

st.markdown(
    "<h2 style='text-align:center;'>Meet Our Project Team</h2>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center;'>"
    "The team behind Manikganj Weather Predictor"
    "</p>",
    unsafe_allow_html=True
)

team_members = [
    {
        "name": "Rayhan Khan",
        "student_id": "0852320005101017",
        "role": "Lead Developer",
        "responsibility": (
            "Application Development, ML Model Integration "
            "& System Implementation"
        ),
        "photo": "rayhan.jpeg"
    },
    {
        "name": "Md. Mizanur Rahman",
        "student_id": "0852320005101019",
        "role": "Research & Thesis Documentation Lead",
        "responsibility": (
            "Research Coordination, Literature Review "
            "& Thesis Documentation"
        ),
        "photo": "mizanur.jpeg"
    },
    {
        "name": "Md. Imran Khan",
        "student_id": "0852320005101023",
        "role": "Research Analyst",
        "responsibility": (
            "Dataset Analysis, Research Support "
            "& Result Interpretation"
        ),
        "photo": "imran.jpeg"
    }
]

team_columns = st.columns(3)

team_photo_folder = project_root / "assets" / "team"

for column, member in zip(team_columns, team_members):

    with column:

        photo_path = team_photo_folder / member["photo"]

        
        if photo_path.exists():
            st.markdown(
                """
                <style>
                .team-photo img {
                    width: 150px;
                    height: 150px;
                    object-fit: cover;
                    border-radius: 50%;
                    border: 3px solid rgba(255,255,255,0.8);
                    box-shadow: 0 5px 20px rgba(0,0,0,0.18);
                }
                </style>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                f'<div class="team-photo">',
                unsafe_allow_html=True
            )
            st.image(str(photo_path), width=150)
            st.markdown("</div>", unsafe_allow_html=True)

        else:
            st.markdown("### Profile Photo")


        st.markdown(f"**{member['name']}**")
        st.caption(f"Student ID: {member['student_id']}")
        st.markdown(f"**{member['role']}**")
        st.write(member["responsibility"])


# --------------------------------
# University Information / Footer
# --------------------------------

st.markdown("---")

st.markdown(
    """
    <div style="
        text-align: center;
        padding: 25px 10px;
        border-radius: 16px;
        background: rgba(128, 128, 128, 0.10);
    ">
        <h3>North Pacific International University of Bangladesh</h3>
        <p>Department of Computer Science and Engineering</p>
        <p>B.Sc. in Computer Science and Engineering</p>
        <p>CSE 14th Batch</p>
        <br>
        <h4>Manikganj Weather Predictor</h4>
        <p>Academic Thesis Project</p>
        <p style="font-size:12px; opacity:0.7;">
            Machine Learning Based Weather Prediction System
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
