# Electricity Consumption Prediction System
> Machine Learning Homework — Industrial Networking & AI Engineering, Year 4, Semester 08
> **Student:** Ahmed Azizi

---

## Overview

This project implements a complete **backend prediction system for electricity consumption** using Machine Learning. The system takes historical daily electricity data and predicts future consumption based on time features, temperature, and consumption patterns.

The model was trained on **1,461 days** of electricity data (2013–2016) and achieves an **R² score of 0.906**, meaning it explains **90.6%** of electricity consumption variance.

---

## Project Structure

```
Homework/
│
├── data/
│   ├── Electricity_consumption_history.csv        ← raw dataset (never modified)
│   ├── Electricity_consumption_history_processed.csv  ← preprocessed dataset
│   └── final_model.pkl                            ← saved trained model
│
├── templates/
│   └── dashboard.html                             ← web dashboard frontend
│
├── 01_explore.py        ← Step 1: Exploratory Data Analysis (EDA)
├── 02_preprocess.py     ← Step 2: Data Preprocessing & Feature Engineering
├── 03_model.py          ← Step 3: Baseline Model Training & Evaluation
├── 04_optimize.py       ← Step 4: Hyperparameter Tuning & Model Optimization
├── 05_predict.py        ← Step 5: Future Predictions (next 7 days)
├── app.py               ← Flask Web Server (Dashboard Backend)
├── requirements.txt     ← Python dependencies
```

---

## Dataset

**File:** `Electricity_consumption_history.csv`

| Column | Description |
|---|---|
| `Date` | Date in DD/MM/YYYY format |
| `Typedejour` | Day type: 1=Sunday, 2=Monday, ..., 7=Saturday |
| `Energie` | Daily electricity consumption in kWh |
| `Tmax` | Maximum temperature in the energy storage compartment (°C) |

**Dataset summary:**
- **1,461 rows** (4 years: 2013–2016)
- **No missing values**
- Energie ranges from **33,273 to 74,027 kWh** with a mean of **48,145 kWh**

---

## Installation

### 1. Clone or extract the project

Place the project folder anywhere on your machine.

### 2. Install dependencies

Open a terminal in the project folder and run:

```bash
pip install -r requirements.txt
```

This installs: `flask`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `matplotlib`, `seaborn`

---

## How to Run — Python Scripts

Run each script in order from the project root directory:

### Step 1 — Exploratory Data Analysis
```bash
python 01_explore.py
```
Loads the raw dataset and displays:
- Shape, data types, missing values
- Basic statistics (mean, max, min, std)
- Average energy per day of week
- 4 charts: consumption over time, energy by day of week, energy vs temperature, energy distribution

### Step 2 — Preprocessing
```bash
python 02_preprocess.py
```
- Converts `Date` column from string to datetime
- Extracts `Month` and `Year` as new features
- Adds `Season` feature (1=Winter, 2=Spring, 3=Summer, 4=Autumn)
- Adds `Energie_Lag1` (yesterday's consumption) and `Energie_Lag7` (7 days ago)
- Saves cleaned data to `data/Electricity_consumption_history_processed.csv`

### Step 3 — Baseline Model
```bash
python 03_model.py
```
- Loads the processed dataset
- Splits data: 80% training / 20% testing
- Trains a **Random Forest Regressor** with default parameters
- Evaluates with MAE, RMSE, and R²

**Baseline results:**
| Metric | Value |
|---|---|
| MAE | 2,120 kWh |
| RMSE | 3,123 kWh |
| R² | 0.774 |

### Step 4 — Optimization
```bash
python 04_optimize.py
```
- Uses **GridSearchCV** to find the best hyperparameters
- Tries combinations of `n_estimators`, `max_depth`, and `min_samples_split`
- Evaluates the optimized model on the test set
- **Saves the final model** to `data/final_model.pkl`

**Optimized results:**
| Metric | Value |
|---|---|
| MAE | 1,420 kWh |
| RMSE | 2,143 kWh |
| R² | **0.906** |

**Best parameters found:**
- `n_estimators = 200`
- `max_depth = 12`
- `min_samples_split = 3`

### Step 5 — Predictions
```bash
python 05_predict.py
```
- Loads the saved model from `data/final_model.pkl`
- Predicts electricity consumption for the **next 7 days** after the dataset ends
- Uses **recursive prediction**: each prediction feeds into the next as a lag feature

**Sample output:**
```
Day 1 (Sunday):     40,541 kWh
Day 2 (Monday):     43,706 kWh
Day 3 (Tuesday):    45,597 kWh
Day 4 (Wednesday):  46,186 kWh
Day 5 (Thursday):   46,423 kWh
Day 6 (Friday):     46,740 kWh
Day 7 (Saturday):   45,915 kWh
```

---

## How to Run — Web Dashboard

The dashboard is a full web application that connects to the trained model in real time.

### 1. Make sure the model is trained first

If you haven't run `04_optimize.py` yet, run it first to generate `final_model.pkl`:
```bash
python 04_optimize.py
```

### 2. Start the Flask server
```bash
python app.py
```

You should see:
```
 * Running on http://127.0.0.1:5000
```

### 3. Open the dashboard

Open your browser and go to:
```
http://127.0.0.1:5000
```

### Dashboard Features

| Section | Description |
|---|---|
| **Stats Cards** | Live dataset statistics (mean, max, min, std) loaded from the data |
| **Model Metrics** | MAE, RMSE, R² scores of the optimized model |
| **Custom Day Prediction** | Enter any date, temperature, and lag values to get an instant prediction |
| **Monthly Chart** | Average consumption per month across 2013–2016 (shows seasonality) |
| **Day of Week Chart** | Average consumption per day of week (shows weekly pattern) |
| **Recent 60 Days** | Last 60 days of historical consumption |
| **Temperature Scatter** | Consumption vs temperature (shows J-shape non-linear relationship) |
| **7-Day Forecast** | Live predictions for the next 7 days from the model |

### API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Serves the dashboard HTML |
| `/data` | GET | Returns historical data as JSON for the charts |
| `/predict` | GET | Returns 7-day forecast as JSON |
| `/predict_day` | POST | Accepts date + conditions, returns single-day prediction |

---

## Model Details

### Algorithm: Random Forest Regressor

A Random Forest is an ensemble of Decision Trees. Each tree is trained on a random subset of the data, and the final prediction is the average of all trees. This makes it robust, accurate, and able to capture non-linear relationships.

### Why Random Forest?

Based on EDA findings:
- The relationship between temperature and consumption is **non-linear (J-shape)** — cold and hot temperatures both cause high consumption (heating and cooling), while mild temperatures cause low consumption
- Simple Linear Regression cannot capture this pattern
- Random Forest handles non-linearity and multiple features naturally

### Feature Engineering

The most impactful improvement came from **lag features**, not hyperparameter tuning:

| Feature | Description | Impact |
|---|---|---|
| `Typedejour` | Day of week (1–7) | Captures weekly patterns |
| `Tmax` | Max temperature | Captures weather effect |
| `Month` | Month (1–12) | Captures seasonality |
| `Year` | Year (2013–2016) | Captures long-term trend |
| `Season` | Season (1–4) | Explicitly encodes seasonal groups |
| `Energie_Lag1` | Yesterday's consumption | **Biggest improvement** |
| `Energie_Lag7` | 7 days ago consumption | Same day last week reference |

### Optimization Journey

| Step | Change | R² |
|---|---|---|
| Baseline | Default RandomForest | 0.774 |
| + Hyperparameter tuning | GridSearchCV | 0.785 |
| + Season feature | Feature engineering | 0.788 |
| + Energie_Lag1 | Yesterday's consumption | 0.887 |
| + Energie_Lag7 | 7 days ago consumption | **0.906** |

**Key lesson:** Feature engineering had far more impact than hyperparameter tuning.

---

## Key EDA Findings

1. **Seasonality** — consumption follows a clear repeating annual pattern (peaks in summer and winter)
2. **Weekly pattern** — Sunday has the lowest consumption, Thursday/Friday have the highest
3. **Non-linear temperature effect** — both cold and hot temperatures lead to high consumption (J-shape)
4. **Right-skewed distribution** — most days have moderate consumption with some high-consumption outliers
5. **No missing values** — the dataset is clean and complete

---

## Requirements

- Python 3.8+
- See `requirements.txt` for all dependencies

---

*Industrial Networking & AI Engineering — Machine Learning Course — 2025*