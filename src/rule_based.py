import numpy as np
from preprocessing import load_and_prepare_data
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt
from visualization import save_figure


def detect_power_failure(X):

    rotational_speed = X["Rotational speed [rpm]"]
    torque = X["Torque [Nm]"]

    angular_velocity = (2 * np.pi * rotational_speed) / 60

    power = torque * angular_velocity

    pwf = (power < 3500) | (power > 9000)

    return pwf.astype(int)


def detect_heat_dissipation_failure(X):

    air_temperature = X["Air temperature [K]"]
    process_temperature = X["Process temperature [K]"]
    rotational_speed = X["Rotational speed [rpm]"]

    temperature_difference = process_temperature - air_temperature

    hdf = (temperature_difference < 8.6) & (rotational_speed < 1380)

    return hdf.astype(int)


def detect_overstrain_failure(X):

    tool_wear = X["Tool wear [min]"]
    torque = X["Torque [Nm]"]
    product_type = X["Type"]

    overstrain = tool_wear * torque

    threshold_mapping = {
        "L": 11000,
        "M": 12000,
        "H": 13000
    }

    threshold = product_type.map(threshold_mapping)

    osf = overstrain > threshold

    return osf.astype(int)


def detect_tool_wear_failure(X, threshold):

    tool_wear = X["Tool wear [min]"]

    twf = tool_wear >= threshold

    return twf.astype(int)


def predict_machine_failure(X):

    pwf = detect_power_failure(X)
    hdf = detect_heat_dissipation_failure(X)
    osf = detect_overstrain_failure(X)

    machine_failure = pwf | hdf | osf

    return machine_failure.astype(int)


def predict_machine_failure_v2(X, threshold):

    original_predictions = predict_machine_failure(X)

    twf = detect_tool_wear_failure(X, threshold)

    machine_failure = original_predictions | twf

    return machine_failure.astype(int)


def optimize_tool_wear_threshold(X_train, y_train):

    baseline_predictions = predict_machine_failure(X_train)
    baseline_f1 = f1_score(y_train, baseline_predictions)

    best_threshold = None
    best_f1 = baseline_f1
    thresholds = []
    f1_scores = []

    for threshold in range(280, -1, -1):

        predictions = predict_machine_failure_v2(
            X_train, threshold
        )

        current_f1 = f1_score(y_train, predictions)
        thresholds.append(threshold)
        f1_scores.append(current_f1)

        if current_f1 > best_f1:

            best_f1 = current_f1
            best_threshold = threshold

    return best_threshold, best_f1, thresholds, f1_scores 


if __name__ == "__main__":

    X_train, X_test, X_train_ml, X_test_ml, y_train, y_test = load_and_prepare_data()

    y_pred_rule = predict_machine_failure(X_test)

    print("\nPredicted machine failure distribution:")
    print(y_pred_rule.value_counts())

    print("\nActual machine failure distribution:")
    print(y_test.value_counts())

    y_pred_train_v1 = predict_machine_failure(X_train)

    baseline_f1 = f1_score(y_train, y_pred_train_v1)

    print("\nBaseline training F1-score:")
    print(baseline_f1)

    best_threshold, best_f1, thresholds, f1_scores = (
        optimize_tool_wear_threshold(X_train, y_train)
    )

    print("\nOptimal tool wear threshold:")
    print(best_threshold)

    print("\nBest training F1-score:")
    print(best_f1)

    print("\nF1-score improvement (percentage points):")
    print((best_f1 - baseline_f1) * 100)

    plt.figure(figsize=(12, 6))

    plt.plot(
        thresholds,
        np.array(f1_scores) * 100,
        label="V2 F1-score"
    )

    plt.axhline(
        y=baseline_f1 * 100,
        color="red",
        linestyle="--",
        label="V1 baseline F1-score"
    )

    plt.xlabel("Tool wear threshold (min)")
    plt.ylabel("Training F1-score (%)")
    plt.title("Tool Wear Threshold Optimization")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    save_figure("threshold_optimization.png")
    plt.show()
