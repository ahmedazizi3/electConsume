# ============================================================
# 04_optimize.py - Hyperparameter Tuning & Model Optimization
# Goal: Find the best model parameters using GridSearchCV
#       and save the final optimized model
# ============================================================

# ── 1. Imports ───────────────────────────────────────────────
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split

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

# ── 5. Define Parameter Grid ─────────────────────────────────
# These are the hyperparameter combinations GridSearchCV will try
# n_estimators    → number of trees in the forest
# max_depth       → maximum depth each tree can grow
# min_samples_split → minimum samples required to split a node
paramGrid = {
    "n_estimators": [180, 200, 220],
    "max_depth": [11, 12, 13],
    "min_samples_split": [2, 3]
}

# ── 6. Grid Search ───────────────────────────────────────────
# GridSearchCV tries all combinations and picks the best one
# cv=5    → 5-fold cross validation
# scoring → optimize for R²
# n_jobs  → use all CPU cores to speed up the search
gridSearch = GridSearchCV(
    estimator=RandomForestRegressor(),
    param_grid=paramGrid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

gridSearch.fit(xTrain, yTrain)

print(f"Best parameters: {gridSearch.best_params_}")
print(f"Best cross-validation R²: {gridSearch.best_score_:.4f}")

# ── 7. Evaluate Best Model on Test Set ───────────────────────
# best_estimator_ is the model with the best found parameters
yPred = gridSearch.best_estimator_.predict(xTest)

print(f"MAE:  {mean_absolute_error(yTest, yPred):.2f}")
print(f"RMSE: {mean_squared_error(yTest, yPred) ** 0.5:.2f}")
print(f"R²:   {r2_score(yTest, yPred):.4f}")

# ── 8. Save Final Model ──────────────────────────────────────
# Save the optimized model to a .pkl file so we don't retrain every time
# 05_predict.py will load this file directly
joblib.dump(gridSearch.best_estimator_, "data/final_model.pkl")
print("Model saved to data/final_model.pkl")