from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from preprocessing import load_and_prepare_data
from rule_based import predict_machine_failure

def evaluate_model(y_true, y_pred):

    cm = confusion_matrix(y_true, y_pred)

    print("\nConfusion matrix:")
    print(cm)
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

def display_results(results):

    print("\nConfusion matrix:")
    print(results["Confusion matrix"])

    print("\nClassification performance:")

    for metric, value in results.items():

        if metric != "Confusion matrix":
            print(f"{metric:<13} {value:.4%}")

if __name__ == "__main__":

    X_train, X_test, X_train_ml, X_test_ml, y_train, y_test = (
        load_and_prepare_data()
    )

    y_pred_rule = predict_machine_failure(X_test)

    rule_results = evaluate_model(y_test, y_pred_rule)

    display_results(rule_results)

