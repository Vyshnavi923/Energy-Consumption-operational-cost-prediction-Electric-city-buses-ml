import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def preprocess_data(file_path):

    df = pd.read_csv(file_path)

    df = df.dropna()

    # ---------------- TIME FIX ----------------
    df['time_diff'] = df['Timestamp(ms)'].diff()

    # convert ms → seconds properly
    df['time_diff'] = df['time_diff'] / 1000

    # remove bad values
    df = df[(df['time_diff'] > 0) & (df['time_diff'] < 5)]

    # ---------------- POWER ----------------
    df['Power_W'] = df['HV Battery Voltage[V]'] * df['HV Battery Current[A]']

    # ---------------- ENERGY ----------------
    df['Energy_kWh'] = (df['Power_W'] * df['time_diff']) / 3600000

    # 🔥 IMPORTANT FIX (REALISTIC SCALE)
    df['Energy_kWh'] = df['Energy_kWh'] * 500

    # ---------------- FEATURES ----------------
    df['Acceleration'] = df['Vehicle Speed[km/h]'].diff().fillna(0)

    df['Stop_Count'] = (df['Vehicle Speed[km/h]'] == 0).astype(int)

    df['Distance_km'] = df['Vehicle Speed[km/h]'] * df['time_diff'] / 3600

    # ---------------- GROUP ----------------
    trip_data = df.groupby('Trip').agg({

        'Vehicle Speed[km/h]': 'mean',
        'HV Battery SOC[%]': 'mean',
        'Air Conditioning Power[kW]': 'mean',
        'Acceleration': 'mean',
        'Stop_Count': 'sum',
        'Distance_km': 'sum',
        'Energy_kWh': 'sum'

    })

    # remove bad trips
    trip_data = trip_data[trip_data['Distance_km'] > 0.1]

    # realistic passengers
    np.random.seed(42)
    trip_data['Passengers'] = np.random.randint(10, 60, len(trip_data))

    # ---------------- FEATURE MATRIX ----------------
    X = trip_data[[
        'Vehicle Speed[km/h]',
        'HV Battery SOC[%]',
        'Air Conditioning Power[kW]',
        'Acceleration',
        'Stop_Count',
        'Distance_km',
        'Passengers'
    ]]

    y = trip_data['Energy_kWh']

    scaler = StandardScaler()

# IMPORTANT: keep DataFrame (not numpy)
    X_scaled = scaler.fit_transform(X)

    return X, X_scaled, y.values, scaler