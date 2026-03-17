# ============================================================
# 03_model.py - Model Training & Evaluation
# Model: Random Forest Regressor
# Goal: Train the model and evaluate its baseline performance
# ============================================================

# ── 1. Imports ───────────────────────────────────────────────
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── 2. Load Processed Data ───────────────────────────────────
electConsumeDF = pd.read_csv("data/Electricity_consumption_history_processed.csv")

# ── 3. Separate Features and Target ──────────────────────────
# X → inputs the model learns from
# y → what the model needs to predict
x = electConsumeDF.drop("Energie", axis=1)
y = electConsumeDF["Energie"]

# ── 4. Train / Test Split ────────────────────────────────────
# 80% training, 20% testing
# random_state=42 ensures reproducibility (same split every run)
xTrain, xTest, yTrain, yTest = train_test_split(x, y, test_size=0.2, random_state=42)

print(f"Train size: {xTrain.shape}, Test size: {xTest.shape}")

# ── 5. Train Model ───────────────────────────────────────────
randomForestRegressorModel = RandomForestRegressor()
randomForestRegressorModel.fit(xTrain, yTrain)
print("Training is done!")

# ── 6. Evaluate Model ────────────────────────────────────────
yPred = randomForestRegressorModel.predict(xTest)

print(f"MAE:  {mean_absolute_error(yTest, yPred):.2f}")
print(f"RMSE: {mean_squared_error(yTest, yPred) ** 0.5:.2f}")
print(f"R²:   {r2_score(yTest, yPred):.4f}")