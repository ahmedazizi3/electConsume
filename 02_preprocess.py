# ============================================================
# 02_preprocess.py - Data Preprocessing & Feature Engineering
# Goal: Clean the data and prepare it for ML modeling
# ============================================================

# ── 1. Imports ───────────────────────────────────────────────
import pandas as pd

# ── 2. Load Raw Data ─────────────────────────────────────────
electConsumeDF = pd.read_csv("data/Electricity_consumption_history.csv")

# ── 3. Convert Date column ───────────────────────────────────
# Date is stored as a string (DD/MM/YYYY), we convert it to datetime
# so we can extract useful time features from it
# dayfirst=True tells pandas our format is DD/MM/YYYY not MM/DD/YYYY
electConsumeDF["Date"] = pd.to_datetime(electConsumeDF["Date"], dayfirst=True)

# ── 4. Feature Engineering ───────────────────────────────────
# Extract Month and Year from the Date column
# Month → captures seasonality (summer/winter patterns)
# Year  → captures long term trend
electConsumeDF["Month"] = electConsumeDF["Date"].dt.month
electConsumeDF["Year"] = electConsumeDF["Date"].dt.year

# ── 5. Drop Date column ──────────────────────────────────────
# We no longer need the raw Date column since we extracted
# everything useful from it (Month and Year)
electConsumeDF = electConsumeDF.drop("Date", axis=1)

def getSeason(month):
    if month in [12, 1, 2]:
        return 1  # Winter
    elif month in [3, 4, 5]:
        return 2  # Spring
    elif month in [6, 7, 8]:
        return 3  # Summer
    else:
        return 4  # Autumn

electConsumeDF["Season"] = electConsumeDF["Month"].apply(getSeason)

electConsumeDF["Energie_Lag1"] = electConsumeDF["Energie"].shift(1)
electConsumeDF["Energie_Lag7"] = electConsumeDF["Energie"].shift(7)
electConsumeDF = electConsumeDF.dropna()

# ── 6. Save Processed Data ───────────────────────────────────
# Save to a new file — never overwrite the raw data!
# index=False prevents pandas from saving the row numbers as a column
electConsumeDF.to_csv("data/Electricity_consumption_history_processed.csv", index=False)

print("Preprocessing done! Final dataframe:")
print(electConsumeDF.head())