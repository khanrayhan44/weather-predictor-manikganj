import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

project_root = Path(__file__).parent.parent

model_path = project_root / "models" / "experiment_c_model.joblib"

model_bundle = joblib.load(model_path)

rain_classifier = model_bundle["rain classifier"]
rain_amount_model = model_bundle["rain_amount_model"]
feature_names = model_bundle["feature_names"]

st.success("Experiment C Model Loaded Successfully!")

st.write("Total Model Features:", len(feature_names))

st.header("Weather Prediction Input")

prediction_date = st.date_input(
    "Select Prediction Date"
)

day = prediction_date.day
month = prediction_date.month
dayofweek = prediction_date.weekday()
dayofyear = prediction_date.timetuple().tm_yday

st.write("Day:", day)
st.write("Month:", month)
st.write("Day of Week:", dayofweek)
st.write("Day of Year:", dayofyear)