from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

from preprocessing import load_and_prepare_data

if __name__ == "__main__":

    X_train, X_test, X_train_ml, X_test_ml, y_train, y_test = (
        load_and_prepare_data()
    )

    model = RandomForestClassifier(
    n_estimators=100,
    criterion="gini",
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    bootstrap=True,
    class_weight="balanced",
    random_state=42
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = cross_validate(
    model,
    X_train_ml,
    y_train,
    cv=cv,
    scoring=["accuracy", "precision", "recall", "f1"],
    return_train_score=True,
    n_jobs=-1
    )

    print("\nBalanced Random Forest:")

    for i, score in enumerate(results["test_f1"], start=1):
        print(f"Fold {i}: {score:.4%}")

    print("\nMean validation performance:")

    for metric in ["accuracy", "precision", "recall", "f1"]:
        print(f"{metric.capitalize():<12} {results[f'test_{metric}'].mean():.4%}")

    print(f"\nMean training F1-score: {results['train_f1'].mean():.4%}")

    print(
        f"F1 standard deviation: "
        f"{results['test_f1'].std() * 100:.4f} percentage points"
    )

