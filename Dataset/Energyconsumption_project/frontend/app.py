import sys
import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(BASE_DIR)

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from backend.preprocessing import preprocess_data
from backend.train_model import train_rf
from backend.predict_energy_cost import predict_energy_cost
from backend.route_efficiency import route_efficiency
from backend.charging_recommendation import charging_recommendation
from backend.fleet_analysis import fleet_cost
from backend.evaluate_model import evaluate

# ---------------- DATA PATH ----------------
DATA_PATH = os.path.join(BASE_DIR, "data", "Electric_bus.csv")

# ---------------- PAGE ----------------
st.set_page_config(page_title="Electric Bus Dashboard", layout="wide")

st.title("⚡ Electric City Bus Energy Consumption and Operational Cost Prediction")
st.write("Random Forest based ML system for electric buses")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    X, X_scaled, y, scaler = preprocess_data(DATA_PATH)
    model, X_test, y_test = train_rf(X_scaled, y)
    rmse, r2 = evaluate(model, X_test, y_test)
    return model, scaler, rmse, r2

model, scaler, rmse, r2 = load_model()

# ---------------- USER INPUT ----------------
st.header("🚌 Enter Trip Details")

col1, col2 = st.columns(2)

with col1:
    avg_speed = st.slider("Average Speed (km/h)", 20, 60, 35)
    soc = st.slider("Battery SOC (%)", 30, 90, 60)

with col2:
    ac_power = st.slider("AC Power (kW)", 0.5, 3.5, 1.5)
    passengers = st.slider("Number of Passengers", 10, 60, 30)

# ---------------- DERIVED FEATURES ----------------
acceleration = avg_speed * 0.02
stop_count = int(passengers / 10)
distance_km = avg_speed * 0.5

input_features = np.array([
    avg_speed,
    soc,
    ac_power,
    acceleration,
    stop_count,
    distance_km,
    passengers
])

feature_names = [
    "Vehicle Speed[km/h]",
    "HV Battery SOC[%]",
    "Air Conditioning Power[kW]",
    "Acceleration",
    "Stop_Count",
    "Distance_km",
    "Passengers"
]

# ================= PREDICT =================
if st.button("Predict"):

    st.subheader("📉 Model Performance")
    st.write(f"RMSE: {rmse:.4f}")
    st.write(f"R² Score: {r2:.4f}")

    input_df = pd.DataFrame([input_features], columns=feature_names)
    input_scaled = scaler.transform(input_df)

    energy, cost = predict_energy_cost(model, input_scaled[0])

    fleet_energy, fleet_cost_val, co2_saved, monthly_energy, monthly_cost, monthly_co2 = fleet_cost(energy, 50, 8)

    # ---------------- KPI ----------------
    st.subheader("📊 Key Performance Indicators")

    c1, c2, c3 = st.columns(3)

    c1.metric("Average Energy Consumption", f"{energy:.2f} kWh")
    c2.metric("Cost per Trip", f"₹{cost:.2f}")
    c3.metric("Fleet Energy (50 buses)", f"{fleet_energy:.2f} kWh")

    # ---------------- RESULTS ----------------
    st.subheader("🔋 Prediction Results")

    colA, colB = st.columns(2)

    with colA:
        st.success(f"Energy Consumption: {energy:.2f} kWh")
        eff, msg = route_efficiency(25, energy)
        st.info(f"Route Efficiency Score: {eff:.2f}")
        st.caption(msg)

    with colB:
        st.success(f"Operational Cost: ₹{cost:.2f}")
        st.warning(charging_recommendation(soc, energy))

    # ---------------- FLEET ----------------
    st.subheader("🚍 Fleet-Level Analysis")

    st.write(f"Total Energy for 50 buses: {fleet_energy:.2f} kWh")
    st.write(f"Total Operational Cost: ₹{fleet_cost_val:.2f}")
    st.write(f"CO₂ Saved: {co2_saved:.2f} kg")

    # ---------------- ENERGY vs SPEED ----------------
    st.subheader("📈 Energy vs Speed")

    speeds = list(range(20, 61, 5))
    energy_vals = []

    for s in speeds:

        acc = s * 0.02
        stop = int(passengers / 10)
        dist = s * 0.5

    temp_df = pd.DataFrame([[
        s, soc, ac_power, acc, stop, dist, passengers
    ]], columns=feature_names)

    temp_scaled = scaler.transform(temp_df)

    e, _ = predict_energy_cost(model, temp_scaled[0])
    energy_vals.append(e)

    fig1, ax1 = plt.subplots()
    ax1.plot(speeds, energy_vals, marker='o')
    ax1.set_xlabel("Speed (km/h)")
    ax1.set_ylabel("Energy (kWh)")
    ax1.grid(True)

    st.pyplot(fig1)
    # ---------------- SOC vs ENERGY ----------------
    st.subheader("🔋 SOC vs Energy")

    soc_vals = list(range(30, 91, 5))
    energy_soc = []

    for s_val in soc_vals:

        temp_df = pd.DataFrame([[
        avg_speed, s_val, ac_power, acceleration, stop_count, distance_km, passengers
        ]], columns=feature_names)

    temp_scaled = scaler.transform(temp_df)

    e, _ = predict_energy_cost(model, temp_scaled[0])
    energy_soc.append(e)

    fig2, ax2 = plt.subplots()
    ax2.plot(soc_vals, energy_soc, marker='o')
    ax2.set_xlabel("SOC (%)")
    ax2.set_ylabel("Energy (kWh)")
    ax2.grid(True)

    st.pyplot(fig2)
    # ---------------- FEATURE IMPORTANCE ----------------
    st.subheader("📊 Feature Importance")

    features = [
        "Speed",
        "SOC",
        "AC Power",
        "Acceleration",
        "Stop Count",
        "Distance",
        "Passengers"
    ]

    importances = model.feature_importances_

    fig3, ax3 = plt.subplots()
    ax3.bar(features, importances)
    ax3.set_title("Feature Importance")
    plt.xticks(rotation=30)

    st.pyplot(fig3)