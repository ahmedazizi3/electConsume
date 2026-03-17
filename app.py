import os
from flask import Flask, jsonify, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load model and data once on startup
model = joblib.load("data/final_model.pkl")
df = pd.read_csv("data/Electricity_consumption_history_processed.csv")

def get_season(month):
    if month in [12, 1, 2]:  return 1  # Winter
    elif month in [3, 4, 5]: return 2  # Spring
    elif month in [6, 7, 8]: return 3  # Summer
    else:                     return 4  # Autumn

@app.route("/")
def index():
    return render_template("dashboard.html")

@app.route("/data")
def data():
    monthly = df.groupby(["Year", "Month"])["Energie"].mean().reset_index()
    dow = df.groupby("Typedejour")["Energie"].mean().reset_index()
    return jsonify({
        "monthly_labels": (monthly["Year"].astype(str) + "-" + monthly["Month"].astype(str).str.zfill(2)).tolist(),
        "monthly_values": monthly["Energie"].round(2).tolist(),
        "dow_labels": ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"],
        "dow_values": dow["Energie"].round(2).tolist(),
        "last60_values": df["Energie"].tail(60).round(2).tolist(),
        "tmax": df["Tmax"].tolist(),
        "energie": df["Energie"].round(2).tolist(),
        "stats": {
            "mean": round(df["Energie"].mean(), 2),
            "max": round(df["Energie"].max(), 2),
            "min": round(df["Energie"].min(), 2),
            "std": round(df["Energie"].std(), 2)
        }
    })

@app.route("/predict")
def predict():
    lag7Values = df["Energie"].tail(7).tolist()
    nextDay = {
        "Typedejour": 1,
        "Tmax": 15,
        "Month": 12,
        "Year": 2016,
        "Season": 1,
        "Energie_Lag1": df["Energie"].iloc[-1],
        "Energie_Lag7": lag7Values[0]
    }
    day_names = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    predictions = []
    for i in range(7):
        prediction = model.predict(pd.DataFrame([nextDay]))[0]
        predictions.append({
            "day": i + 1,
            "day_name": day_names[nextDay["Typedejour"] - 1],
            "value": round(prediction, 2)
        })
        nextDay["Energie_Lag1"] = prediction
        nextDay["Energie_Lag7"] = lag7Values[i]
        nextDay["Typedejour"] = (nextDay["Typedejour"] % 7) + 1
    return jsonify({"predictions": predictions})

@app.route("/predict_day", methods=["POST"])
def predict_day():
    user_input = request.get_json()

    # Parse the date to extract time features
    date = pd.to_datetime(user_input["date"], dayfirst=True)
    typedejour = date.weekday() + 2  # Monday=0 → 2, ..., Saturday=5 → 7
    if typedejour > 7:
        typedejour = 1  # Sunday fix

    features = {
        "Typedejour": typedejour,
        "Tmax": float(user_input["tmax"]),
        "Month": date.month,
        "Year": date.year,
        "Season": get_season(date.month),
        "Energie_Lag1": float(user_input["lag1"]),
        "Energie_Lag7": float(user_input["lag7"])
    }

    prediction = model.predict(pd.DataFrame([features]))[0]

    return jsonify({
        "date": user_input["date"],
        "day_name": date.strftime("%A"),
        "predicted": round(prediction, 2)
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)