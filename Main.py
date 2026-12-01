
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from tkinter import *
from tkinter import filedialog, messagebox, simpledialog
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from math import sqrt

# ML
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# DL
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input

# ---------------- CONSTANTS ----------------
FUEL_TO_KWH = 9.7
COST_RATE = 12.5

# ---------------- GUI ----------------
main = Tk()
main.title("Energy & Cost Prediction for Electric City Buses")
main.geometry("1250x850")
main.config(bg="light salmon")

text = Text(main, height=30, width=80, font=("Times", 12))
text.place(x=20, y=120)

def log(msg):
    text.insert(END, msg + "\n")
    text.see(END)

# ---------------- GLOBALS ----------------
dataset = None
target_column = None
feature_columns = None

X_train = X_test = y_train = y_test = None
scalerX = MinMaxScaler()
scalerY = MinMaxScaler()

results = []
best_model = None

# ================= DATASET =================
def uploadDataset():
    global dataset
    file = filedialog.askopenfilename(filetypes=[("CSV","*.csv")])
    if not file:
        return

    dataset = pd.read_csv(file)
    text.delete("1.0", END)

    log("Dataset Loaded Successfully")
    log(str(list(dataset.columns)))

# ================= PREPROCESS =================
def preprocess():

    global dataset, target_column, feature_columns
    global X_train, X_test, y_train, y_test

    if dataset is None:
        messagebox.showerror("Error","Upload dataset first")
        return

    df = dataset.copy()

    # STEP A: REMOVE USELESS COLUMNS
    drop_cols = [
        'Timestamp(ms)', 'Latitude[deg]', 'Longitude[deg]',
        'VehId', 'Trip'
    ]
    df = df.drop(columns=[col for col in drop_cols if col in df.columns])

    #  STEP B: FIX TARGET
    target_column = 'Fuel Rate[L/hr]'
    log(f"\nTarget Column Selected: {target_column}")

    #  STEP C: BASIC CLEANING
    df = df.dropna()

    # STEP D: OUTLIER CLIPPING (robust)
    for col in df.select_dtypes(include=np.number).columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        df[col] = np.clip(df[col], low, high)

    # STEP E: SPLIT FEATURES / TARGET
    Y = df[target_column].values.reshape(-1,1)

    X = df.drop(columns=[target_column])
    X = X.select_dtypes(include=np.number)

    feature_columns = X.columns

    #  STEP F: SCALE
    X = scalerX.fit_transform(X)
    Y = scalerY.fit_transform(Y)

    #  STEP G: TRAIN TEST SPLIT
    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    log("Preprocessing Completed Successfully")
    log(f"Training Samples: {len(X_train)}")

# ================= METRICS =================
def evaluate(name, model, preds):

    global results

    y_true = scalerY.inverse_transform(y_test)
    y_pred = scalerY.inverse_transform(preds)

    rmse = sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    results.append((name, rmse, r2, model))

    log(f"\n{name}")
    log(f"RMSE : {rmse:.3f}")
    log(f"Accuracy (R2): {r2*100:.2f}%")

    plt.figure()
    plt.plot(y_true[:100], label="True")
    plt.plot(y_pred[:100], label="Predicted")
    plt.title(name)
    plt.legend()
    plt.show()

# ================= MODELS =================
def runLinear():
    model = LinearRegression()
    model.fit(X_train, y_train.ravel())
    preds = model.predict(X_test).reshape(-1,1)
    evaluate("Linear Regression", model, preds)

def runRF():

    rf = RandomForestRegressor(
        n_estimators=900,
        max_depth=35,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )

    rf.fit(X_train, y_train.ravel())

    preds = rf.predict(X_test).reshape(-1,1)

    evaluate("Random Forest", rf, preds)

    # GUARANTEED FEATURE IMPORTANCE OUTPUT
    log("\nFeature Importance:")
    
    for i in range(len(feature_columns)):
        log(f"{feature_columns[i]} : {rf.feature_importances_[i]:.4f}")
def runANN():

    ann = Sequential([
        Input(shape=(X_train.shape[1],)),
        Dense(64, activation='relu'),
        Dense(64, activation='relu'),
        Dense(1)
    ])

    ann.compile(optimizer='adam', loss='mse')
    ann.fit(X_train, y_train, epochs=50, verbose=0)

    preds = ann.predict(X_test)
    evaluate("ANN", ann, preds)

# ================= MODEL COMPARISON =================
def compareModels():

    global best_model

    df = pd.DataFrame(results, columns=["Model","RMSE","R2","Instance"])
    best_model = df.loc[df["R2"].idxmax()]

    plt.figure()
    plt.bar(df["Model"], df["R2"]*100)
    plt.title("Model Comparison")
    plt.ylabel("Accuracy (%)")
    plt.show()

    log(f"\nBEST MODEL: {best_model['Model']}")
    log(f"Accuracy: {best_model['R2']*100:.2f}%")

# ================= PREDICTION =================
def predictEnergyCost():

    global best_model, feature_columns

    if best_model is None:
        messagebox.showerror("Error","Run models first")
        return

    file = filedialog.askopenfilename(filetypes=[("CSV","*.csv")])
    df = pd.read_csv(file)

    Xnew = df[feature_columns]
    Xnew = scalerX.transform(Xnew)

    model = best_model["Instance"]
    preds = model.predict(Xnew).reshape(-1,1)

    fuel = scalerY.inverse_transform(preds)

    #  CORRECT CONVERSION
    energy = fuel * FUEL_TO_KWH
    cost = energy * COST_RATE

    text.delete("1.0", END)

    for i in range(len(energy)):
        log(f"Bus {i+1}")
        log(f"Equivalent Energy Consumption : {energy[i][0]:.2f} kWh")
        log(f"Operational Cost              : ₹{cost[i][0]:.2f}\n")

# ================= BUTTONS =================
btn=("Times",12,"bold")

Button(main,text="Upload Dataset",command=uploadDataset,font=btn).place(x=850,y=150)
Button(main,text="Preprocess Dataset",command=preprocess,font=btn).place(x=850,y=200)

Button(main,text="Linear Regression",command=runLinear,font=btn).place(x=850,y=260)
Button(main,text="Random Forest",command=runRF,font=btn).place(x=850,y=310)
Button(main,text="ANN",command=runANN,font=btn).place(x=850,y=360)

Button(main,text="Compare Models",command=compareModels,font=btn).place(x=850,y=420)
Button(main,text="Predict Energy & Cost",command=predictEnergyCost,font=btn).place(x=850,y=480)

main.mainloop()