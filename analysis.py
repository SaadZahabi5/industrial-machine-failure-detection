import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 1. Load the dataset
df = pd.read_csv("data/ai4i2020.csv")

# 2. Display the first five observations
print("\nFirst five observations:")
print(df.head())

# 3. Check dataset dimensions
print("\nDataset dimensions:")
print(df.shape)

# 4. Inspect column information
print("\nDataset information:")
df.info()

# 5. Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# 6. Check duplicate rows
print("\nDuplicate rows:")
print(df.duplicated().sum())

# 7. Check duplicate rows excluding identifiers
print("\nDuplicate rows excluding identifiers:")
print(df.drop(columns=["UDI", "Product ID"]).duplicated().sum())

# 8. Select numerical input features
numerical_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

# 9. Calculate descriptive statistics
print("\nDescriptive statistics:")
print(df[numerical_features].describe().round(2).T)

# 10. Machine failure distribution
print("\nMachine failure distribution:")
print(df["Machine failure"].value_counts())

# 11. Machine failure percentages
print("\nMachine failure percentages:")
print(df["Machine failure"].value_counts(normalize=True) * 100)

# 12. Select failure type columns
failure_types = ["TWF", "HDF", "PWF", "OSF", "RNF"]

# 13. Count each failure type
print("\nFailure type distribution:")
print(df[failure_types].sum())

# 14. Count failure mechanisms per observation
failures_per_row = df[failure_types].sum(axis=1)

print("\nNumber of failure mechanisms per observation:")
print(failures_per_row.value_counts().sort_index())

# 15. Check consistency of failure labels
expected_failure = (failures_per_row > 0).astype(int)

inconsistent_rows = expected_failure != df["Machine failure"]

print("\nInconsistent failure labels:")
print(inconsistent_rows.sum())

# 16. Categorize label inconsistencies

case_a = (expected_failure == 1) & (df["Machine failure"] == 0)

case_b = (expected_failure == 0) & (df["Machine failure"] == 1)

print("\nFailure flag exists but machine failure is 0:")
print(case_a.sum())

print("\nNo failure flag but machine failure is 1:")
print(case_b.sum())

# 17. Investigate inconsistent failure labels
print("\nFailure types in Case A:")
print(df.loc[case_a, failure_types].sum())

print("\nObservations in Case B:")
print(df.loc[case_b].to_string(index=False))

# 18. Visualize numerical feature distributions
df[numerical_features].hist(
    bins=30,
    figsize=(12, 8),
    edgecolor="black"
)

plt.tight_layout()

# 19. Calculate the correlation matrix
correlation_matrix = df[numerical_features].corr()

print("\nCorrelation matrix:")
print(correlation_matrix.round(2))

# 20. Visualize the correlation matrix
plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1
)

plt.title("Feature Correlation Matrix")
plt.tight_layout()

# 21. Rotational speed vs. torque
plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Rotational speed [rpm]",
    y="Torque [Nm]",
    hue="Machine failure",
    palette={0: "blue", 1: "red"},
    alpha=0.6
)

plt.title("Rotational Speed vs Torque")
plt.tight_layout()

# 22. Air temperature vs. process temperature
plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Air temperature [K]",
    y="Process temperature [K]",
    hue="Machine failure",
    palette={0: "blue", 1: "red"},
    alpha=0.6
)

plt.title("Air Temperature vs Process Temperature")
plt.tight_layout()

# 23.1 Calculate mechanical power
power = (
    df["Torque [Nm]"] *
    df["Rotational speed [rpm]"] *
    2 * np.pi / 60
)

print("\nMechanical power statistics:")
print(power.describe().round(2))

# Predict power failure using mathematics
predicted_pwf = ((power < 3500) | (power > 9000)).astype(int)

print("\nMathematically predicted power failures:")
print(predicted_pwf.sum())

print("\nActual power failure flags:")
print(df["PWF"].sum())

pwf_mismatches = predicted_pwf != df["PWF"]

print("\nPower failure mismatches:")
print(pwf_mismatches.sum())

# 23.2 Calculate temperature difference
temperature_difference = (
    df["Process temperature [K]"] -
    df["Air temperature [K]"]
)

# Predict heat dissipation failure
predicted_hdf = (
    (temperature_difference < 8.6) &
    (df["Rotational speed [rpm]"] < 1380)
).astype(int)

# Compare predicted and actual failure counts
print("\nMathematically predicted heat dissipation failures:")
print(predicted_hdf.sum())

print("\nActual heat dissipation failure flags:")
print(df["HDF"].sum())

# Verify individual predictions
hdf_mismatches = predicted_hdf != df["HDF"]

print("\nHeat dissipation failure mismatches:")
print(hdf_mismatches.sum())

# 23.3 Calculate wear-load indicator
wear_load = df["Tool wear [min]"] * df["Torque [Nm]"]

# Define thresholds for each product type
thresholds = {
    "L": 11000,
    "M": 12000,
    "H": 13000
}

osf_threshold = df["Type"].map(thresholds)

# Predict overstrain failure
predicted_osf = (wear_load > osf_threshold).astype(int)

print("\nMathematically predicted overstrain failures:")
print(predicted_osf.sum())

print("\nActual overstrain failure flags:")
print(df["OSF"].sum())

# Verify individual predictions
osf_mismatches = predicted_osf != df["OSF"]

print("\nOverstrain failure mismatches:")
print(osf_mismatches.sum())

# Display all figures
plt.show()