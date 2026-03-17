# ============================================================
# 01_explore.py - Exploratory Data Analysis (EDA)
# Goal: Understand the dataset before any modeling
# ============================================================

# ── 1. Imports ───────────────────────────────────────────────
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt

# ── 2. Load Data ─────────────────────────────────────────────
# Read the CSV file into a DataFrame
electConsumeDF = pd.read_csv("data/Electricity_consumption_history.csv")

# ── 3. Basic Exploration ──────────────────────────────────────

# 3.1. Shape: how many rows and columns do we have?
print(f"Shape: {electConsumeDF.shape}\n")

# 3.2. First 5 rows: quick look at the raw data
print(f"First 5 rows:\n{electConsumeDF.head()}\n")

# 3.3. Data types and missing values (all at once using .info())
# Non-Null Count tells us if there are missing values
print("Data types and missing values:")
electConsumeDF.info()
print()

# 3.4. Basic statistics for numerical columns only
# (Date column is skipped because it's a string)
print("Count:")
print(electConsumeDF.count())
print()

print("Mean (average value of each column):")
for col in electConsumeDF:
    if electConsumeDF[col].dtype == "int64" or electConsumeDF[col].dtype == "float64":
        print(f"  {col}: {electConsumeDF[col].mean():.2f}")
print()

print("Max (highest value in each column):")
for col in electConsumeDF:
    if electConsumeDF[col].dtype == "int64" or electConsumeDF[col].dtype == "float64":
        print(f"  {col}: {electConsumeDF[col].max():.2f}")
print()

print("Min (lowest value in each column):")
for col in electConsumeDF:
    if electConsumeDF[col].dtype == "int64" or electConsumeDF[col].dtype == "float64":
        print(f"  {col}: {electConsumeDF[col].min():.2f}")
print()

print("Standard Deviation (how spread out the values are):")
for col in electConsumeDF:
    if electConsumeDF[col].dtype == "int64" or electConsumeDF[col].dtype == "float64":
        print(f"  {col}: {electConsumeDF[col].std():.2f}")
print()

# ── 4. Day Analysis ───────────────────────────────────────────

# 4.1. Map Typedejour numbers to actual day names for readability
# 1=Sunday, 2=Monday, ..., 7=Saturday
days = {
    1: "Sunday",
    2: "Monday",
    3: "Tuesday",
    4: "Wednesday",
    5: "Thursday",
    6: "Friday",
    7: "Saturday"
}
electConsumeDF["Days"] = electConsumeDF["Typedejour"].map(days)

# 4.2. Average energy consumption per day of week
# groupby groups all rows with the same day, then we calculate the mean Energie
avgEnergyPerDay = electConsumeDF.groupby("Days")["Energie"].mean()
print(f"Average energy consumption per day of week:\n{avgEnergyPerDay}\n")

# ── 5. Visualizations ─────────────────────────────────────────
# Create a 2x2 grid of subplots (4 charts in one figure)
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle("Electricity Consumption - EDA", fontsize=16)

# 5.1. [Top Left] Energy over time → reveals seasonality patterns
axes[0, 0].plot(electConsumeDF["Date"], electConsumeDF["Energie"])
axes[0, 0].set_title("Energy Consumption Over Time")
axes[0, 0].set_xlabel("Date")
axes[0, 0].set_ylabel("Energie")

# 5.2. [Top Right] Energy by day of week → reveals weekly patterns
sns.boxplot(
    electConsumeDF,
    x=electConsumeDF["Days"],
    y=electConsumeDF["Energie"],
    ax=axes[0, 1]
)
axes[0, 1].set_title("Energy by Day of Week")

# 5.3. [Bottom Left] Energy vs Temperature → reveals J-shape non-linear relationship
axes[1, 0].scatter(x=electConsumeDF["Tmax"], y=electConsumeDF["Energie"])
axes[1, 0].set_title("Energy vs Max Temperature")
axes[1, 0].set_xlabel("Tmax")
axes[1, 0].set_ylabel("Energie")

# 5.4. [Bottom Right] Energy distribution → reveals right skew
sns.histplot(data=electConsumeDF["Energie"], ax=axes[1, 1])
axes[1, 1].set_title("Energy Distribution")

plt.tight_layout()
plt.show()