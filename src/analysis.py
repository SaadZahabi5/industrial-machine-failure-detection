import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from preprocessing import load_and_prepare_data, DATA_PATH
from visualization import save_figure


# 1. Load and inspect the dataset

df = pd.read_csv(DATA_PATH)

print("\nFirst five observations:")
print(df.head())

print("\nDataset dimensions:", df.shape)

print("\nDataset information:")
df.info()


# 2. Data quality verification

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print(
    "Duplicate rows excluding identifiers:",
    df.drop(columns=["UDI", "Product ID"]).duplicated().sum()
)


# 3. Descriptive statistics

numerical_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

print("\nDescriptive statistics:")
print(df[numerical_features].describe().round(2).T)


# 4. Machine failure distribution

failure_distribution = pd.DataFrame({
    "Count": df["Machine failure"].value_counts(),
    "Percentage (%)": df["Machine failure"].value_counts(
        normalize=True
    ) * 100
})

print("\nMachine failure distribution:")
print(failure_distribution.round(2))


# 5. Failure mechanism analysis

failure_types = ["TWF", "HDF", "PWF", "OSF", "RNF"]

print("\nFailure type distribution:")
print(df[failure_types].sum())

failures_per_row = df[failure_types].sum(axis=1)

print("\nNumber of failure mechanisms per observation:")
print(failures_per_row.value_counts().sort_index())


# 6. Failure label consistency analysis

expected_failure = (failures_per_row > 0).astype(int)

inconsistent_rows = expected_failure != df["Machine failure"]

case_a = (expected_failure == 1) & (df["Machine failure"] == 0)

case_b = (expected_failure == 0) & (df["Machine failure"] == 1)

print("\nFailure label inconsistencies:")
print("Total inconsistencies:", inconsistent_rows.sum())
print("Failure flag exists but machine failure is 0:", case_a.sum())
print("No failure flag but machine failure is 1:", case_b.sum())

print("\nFailure types in Case A:")
print(df.loc[case_a, failure_types].sum())

print("\nObservations in Case B:")
print(df.loc[case_b].to_string(index=False))


# 7. Numerical feature distributions

df[numerical_features].hist(
    bins=30,
    figsize=(12, 8),
    edgecolor="black"
)

plt.tight_layout()

save_figure("feature_distributions.png")


# 8. Correlation analysis

correlation_matrix = df[numerical_features].corr()

print("\nCorrelation matrix:")
print(correlation_matrix.round(2))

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

save_figure("correlation_matrix.png")


# 9. Rotational speed vs. torque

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

save_figure("rotational_speed_vs_torque.png")


# 10. Air temperature vs. process temperature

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

save_figure("air_vs_process_temperature.png")


# 11. Mathematical failure rule verification

# 11.1 Power failure (PWF)

power = (
    df["Torque [Nm]"] *
    df["Rotational speed [rpm]"] *
    2 * np.pi / 60
)

print("\nMechanical power statistics:")
print(power.describe().round(2))

predicted_pwf = ((power < 3500) | (power > 9000)).astype(int)

pwf_mismatches = predicted_pwf != df["PWF"]


# 11.2 Heat dissipation failure (HDF)

temperature_difference = (
    df["Process temperature [K]"] -
    df["Air temperature [K]"]
)

predicted_hdf = (
    (temperature_difference < 8.6) &
    (df["Rotational speed [rpm]"] < 1380)
).astype(int)

hdf_mismatches = predicted_hdf != df["HDF"]


# 11.3 Overstrain failure (OSF)

wear_load = df["Tool wear [min]"] * df["Torque [Nm]"]

thresholds = {
    "L": 11000,
    "M": 12000,
    "H": 13000
}

osf_threshold = df["Type"].map(thresholds)

predicted_osf = (wear_load > osf_threshold).astype(int)

osf_mismatches = predicted_osf != df["OSF"]


# 11.4 Mathematical verification summary

rule_verification = pd.DataFrame({
    "Predicted": [
        predicted_pwf.sum(),
        predicted_hdf.sum(),
        predicted_osf.sum()
    ],
    "Actual": [
        df["PWF"].sum(),
        df["HDF"].sum(),
        df["OSF"].sum()
    ],
    "Mismatches": [
        pwf_mismatches.sum(),
        hdf_mismatches.sum(),
        osf_mismatches.sum()
    ]
}, index=["PWF", "HDF", "OSF"])

print("\nMathematical rule verification:")
print(rule_verification)


# 12. Tool wear failure probability analysis

X_train, X_test, X_train_ml, X_test_ml, y_train, y_test = (
    load_and_prepare_data()
)

training_data = df.loc[X_train.index].copy()

bins = np.arange(0, 281, 10)

training_data["Wear interval"] = pd.cut(
    training_data["Tool wear [min]"],
    bins=bins,
    right=False
)

wear_statistics = training_data.groupby(
    "Wear interval",
    observed=True
).agg(
    total_observations=("Machine failure", "count"),
    machine_failures=("Machine failure", "sum"),
    tool_wear_failures=("TWF", "sum")
)

wear_statistics["Machine failure probability"] = (
    wear_statistics["machine_failures"]
    / wear_statistics["total_observations"]
)

wear_statistics["TWF probability"] = (
    wear_statistics["tool_wear_failures"]
    / wear_statistics["total_observations"]
)

print("\nTool wear failure statistics:")
print(wear_statistics.to_string())


# 13. Tool wear failure probability visualization

plt.figure(figsize=(14, 6))

plt.plot(
    wear_statistics.index.astype(str),
    wear_statistics["TWF probability"] * 100,
    marker="o",
    label="Tool wear failure probability"
)

plt.plot(
    wear_statistics.index.astype(str),
    wear_statistics["Machine failure probability"] * 100,
    marker="s",
    label="Overall machine failure probability"
)

plt.xlabel("Tool wear interval (min)")
plt.ylabel("Observed failure probability (%)")
plt.title("Relationship Between Tool Wear and Machine Failure")
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.tight_layout()

save_figure("tool_wear_probability.png")


# Display all figures

plt.show()