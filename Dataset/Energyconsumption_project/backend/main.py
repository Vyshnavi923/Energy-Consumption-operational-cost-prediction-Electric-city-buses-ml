from preprocessing import preprocess_data
from train_model import train_rf
from evaluate_model import evaluate
from predict_energy_cost import predict_energy_cost
from route_efficiency import route_efficiency
from charging_recommendation import charging_recommendation
from fleet_analysis import fleet_cost
from what_if_analysis import what_if
import numpy as np

# ---------------- LOAD & PREPROCESS ----------------
X, y, scaler = preprocess_data("data/Electric_bus.csv")

# ---------------- TRAIN MODEL ----------------
model, X_test, y_test = train_rf(X, y)

# ---------------- EVALUATE ----------------
rmse, r2 = evaluate(model, X_test, y_test)
print("RMSE:", rmse)
print("R2 Score:", r2)

# ---------------- SINGLE TRIP PREDICTION ----------------
sample_input = X_test[0]
energy, cost = predict_energy_cost(model, sample_input)

print("\n--- Single Trip Prediction ---")
print("Predicted Energy (kWh):", energy)
print("Predicted Cost (₹):", cost)
if energy == 0:
    print("Note: Energy prediction is negligible for this trip.")
# ---------------- EXTRA FEATURE 1: ROUTE EFFICIENCY ----------------
distance = 25  # km
eff = route_efficiency(distance, energy)
print("\nRoute Efficiency Score:", eff)

# ---------------- EXTRA FEATURE 2: CHARGING RECOMMENDATION ----------------
battery_capacity = 300  # kWh
charge_msg = charging_recommendation(energy, battery_capacity)
print("Charging Recommendation:", charge_msg)

# ---------------- EXTRA FEATURE 3: FLEET ANALYSIS ----------------
total_energy, total_cost = fleet_cost(energy, 50, 8)
print("\nFleet Energy Consumption:", total_energy)
print("Fleet Operational Cost (₹):", total_cost)

# ---------------- EXTRA FEATURE 4: WHAT-IF SCENARIO ----------------
speed = np.array([30, 35, 40, 28, 32])
passengers = 40
what_if_energy = what_if(model, speed, passengers)
print("\nWhat-If Scenario Energy (kWh):", max(0, what_if_energy))
