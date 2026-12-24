import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from preprocessing import load_and_prepare_data, DATA_PATH

from rule_based import predict_machine_failure

from machine_learning import train_forest, predict_failure

from terminal import section, subsection, show_table


# Calculate classification metrics and the confusion matrix.
def evaluate_model(y_true, y_pred):

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(y_true, y_pred, zero_division=0)

    recall = recall_score(y_true, y_pred, zero_division=0)

    f1 = f1_score(y_true, y_pred, zero_division=0)

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    return {
        "Confusion matrix": cm,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "Specificity": specificity
    }


# Identify failures detected by both, either or neither classifier.
def analyze_prediction_overlap(y_true, y_pred_rule, y_pred_ml):

    detected_by_both = (
        (y_true == 1) &
        (y_pred_rule == 1) &
        (y_pred_ml == 1)
    )

    detected_only_by_rule = (
        (y_true == 1) &
        (y_pred_rule == 1) &
        (y_pred_ml == 0)
    )

    detected_only_by_ml = (
        (y_true == 1) &
        (y_pred_rule == 0) &
        (y_pred_ml == 1)
    )

    missed_by_both = (
        (y_true == 1) &
        (y_pred_rule == 0) &
        (y_pred_ml == 0)
    )

    return {
        "Detected by both": detected_by_both.sum(),
        "Detected only by rule-based": detected_only_by_rule.sum(),
        "Detected only by ML": detected_only_by_ml.sum(),
        "Missed by both": missed_by_both.sum()
    }


# Evaluate failure detection performance by failure mechanism.
# Compare failure detection across individual failure mechanisms.
def analyze_failure_mechanisms(y_true, predictions):

    df = pd.read_csv(DATA_PATH)

    test_data = df.loc[y_true.index].copy()

    failure_types = ["TWF", "HDF", "PWF", "OSF", "RNF"]

    for model_name, prediction in predictions.items():

        test_data[model_name] = prediction

    results = []

    for failure in failure_types:

        actual_failures = test_data[
            (test_data[failure] == 1) &
            (test_data["Machine failure"] == 1)
        ]

        row = {
            "Mechanism": failure,
            "Actual": len(actual_failures)
        }

        for model_name in predictions:

            row[model_name] = actual_failures[model_name].sum()

        results.append(row)

    return pd.DataFrame(results)


# Display classification metrics and confusion matrix counts side by side.
def display_results(results):

    section("MODEL PERFORMANCE COMPARISON")

    metrics = {}
    confusion_counts = {}

    for model_name, model_results in results.items():

        metrics[model_name] = {}

        for metric, value in model_results.items():

            if metric != "Confusion matrix":

                metrics[model_name][metric] = f"{value:.4%}"

        confusion_counts[model_name] = (
            model_results["Confusion matrix"].ravel()
        )

    metrics_table = pd.DataFrame(metrics)

    confusion_table = pd.DataFrame(
        confusion_counts,
        index=[
            "True negatives",
            "False positives",
            "False negatives",
            "True positives"
        ]
    )

    subsection("Classification Metrics")

    show_table(metrics_table, index=True)

    subsection("Confusion Matrix Counts")

    show_table(confusion_table, index=True)


# Compare the rule-based classifier with the selected Random Forest.
def main():

    # Load and prepare the dataset.
    X_train, X_test, X_train_ml, X_test_ml, y_train, y_test = (
        load_and_prepare_data()
    )

    # Generate rule-based predictions.
    y_pred_rule = predict_machine_failure(X_test)

    # Train the selected regularized Random Forest.
    model = train_forest(X_train_ml, y_train)

    # Generate machine learning predictions.
    y_pred_ml = predict_failure(model, X_test_ml)

    # Evaluate both classifiers.
    rule_results = evaluate_model(y_test, y_pred_rule)

    ml_results = evaluate_model(y_test, y_pred_ml)

    results = {
        "Rule-based": rule_results,
        "Random Forest": ml_results
    }

    # Display comparative classification performance.
    display_results(results)

    # Analyze prediction overlap.
    overlap_results = analyze_prediction_overlap(
        y_test,
        y_pred_rule,
        y_pred_ml
    )

    section("PREDICTION OVERLAP ANALYSIS")

    subsection("Detection of Actual Machine Failures")

    for category, count in overlap_results.items():

        print(f"{category:<30} {count}")

    print(f"\nTotal actual failures: {y_test.sum()}")

    # Analyze detection performance by failure mechanism.
    predictions = {
        "Rule-based": y_pred_rule,
        "Random Forest": y_pred_ml
    }

    mechanism_results = analyze_failure_mechanisms(
        y_test,
        predictions
    )

    section("FAILURE MECHANISM ANALYSIS")

    subsection("Detected Failures by Mechanism")

    show_table(mechanism_results)


if __name__ == "__main__":
    main()
