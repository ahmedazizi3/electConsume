# ============================================================
# 05_predict.py - Future Electricity Consumption Prediction
# Goal: Load the saved model and predict the next 7 days
# ============================================================

# ── 1. Imports ───────────────────────────────────────────────
import joblib
import pandas as pd

# ── 2. Load Saved Model ──────────────────────────────────────
# Load the optimized model saved by 04_optimize.py
model = joblib.load("data/final_model.pkl")

# ── 3. Load Processed Data ───────────────────────────────────
# We need the last 7 rows to extract lag values for prediction
electConsumeDF = pd.read_csv("data/Electricity_consumption_history_processed.csv")
print("Last 7 days of dataset:")
print(electConsumeDF.tail(7))

# ── 4. Prepare Lag Values ────────────────────────────────────
# Energie_Lag7 for the next 7 days = last 7 Energie values in the dataset
# These are consumed one by one in each prediction iteration
lag7Values = electConsumeDF["Energie"].tail(7).tolist()

# ── 5. Define Starting Point ─────────────────────────────────
# The first day to predict is the day after the last row in the dataset
# Last row: Typedejour=7 (Saturday) → next day is Sunday (1)
# Energie_Lag1 = last known consumption value
nextDay = {
    "Typedejour": 1,       # Sunday (day after last Saturday)
    "Tmax": 15,            # assumed winter average temperature
    "Month": 12,           # December
    "Year": 2016,
    "Season": 1,           # Winter
    "Energie_Lag1": 44145.42357,   # last known day's consumption
    "Energie_Lag7": 40269.50886    # 7 days ago consumption
}

# ── 6. Recursive Prediction Loop ─────────────────────────────
# Predict 7 days ahead, each prediction feeds into the next
# This is called recursive/iterative forecasting
print("\nPredicted electricity consumption for the next 7 days:")
for i in range(7):
    # Predict using current day's features
    prediction = model.predict(pd.DataFrame([nextDay]))[0]
    print(f"  Day {i+1} (Typedejour={nextDay['Typedejour']}): {prediction:.2f} kWh")

    # Update features for the next iteration
    nextDay["Energie_Lag1"] = prediction                    # yesterday = current prediction
    nextDay["Energie_Lag7"] = lag7Values[i]                 # shift through last 7 known values
    nextDay["Typedejour"] = (nextDay["Typedejour"] % 7) + 1 # cycle through days 1→2→...→7→1