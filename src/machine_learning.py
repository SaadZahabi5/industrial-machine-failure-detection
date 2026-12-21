from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
    GridSearchCV
)
from sklearn.metrics import f1_score
import numpy as np
from preprocessing import load_and_prepare_data

def optimize_threshold(model, X_train, y_train, cv):

    splits = list(cv.split(X_train, y_train))

    probabilities = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=splits,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    thresholds = [0.50] + [
        i / 100 for i in range(5, 96) if i != 50
    ]

    best_threshold = 0.50
    best_f1 = -1

    for threshold in thresholds:

        predictions = (probabilities > threshold).astype(int)

        fold_scores = []

        for _, validation_indices in splits:

            score = f1_score(
                y_train.iloc[validation_indices],
                predictions[validation_indices]
            )

            fold_scores.append(score)

        mean_f1 = np.mean(fold_scores)

        if mean_f1 > best_f1:
            best_f1 = mean_f1
            best_threshold = threshold

    return best_threshold, best_f1

def optimize_model(model, X_train, y_train, cv):

    parameter_grid = {
    "n_estimators": [50],
    "max_depth": [None],
    "min_samples_leaf": [1],
    "max_features": ["sqrt", 3, None],
    "class_weight": [
        None,
        "balanced",
        {0: 1, 1: 5},
        {0: 1, 1: 10},
        {0: 1, 1: 20}
    ]
}

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=parameter_grid,
        scoring=["accuracy", "precision", "recall", "f1"],
        refit="f1",
        cv=cv,
        return_train_score=True,
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    return grid_search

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

    print("\nStarting hyperparameter optimization...")

    grid_search = optimize_model(
        model,
        X_train_ml,
        y_train,
        cv
    )

    print("\nBest hyperparameters:")

    for parameter, value in grid_search.best_params_.items():
        print(f"{parameter:<20} {value}")

    print(
        f"\nBest mean validation F1-score: "
        f"{grid_search.best_score_:.4%}"
    )
    
    best_index = grid_search.best_index_
    cv_results = grid_search.cv_results_

    print("\nOptimized Random Forest performance:")

    for metric in ["accuracy", "precision", "recall", "f1"]:

        score = cv_results[f"mean_test_{metric}"][best_index]

        print(f"{metric.capitalize():<12} {score:.4%}")

    print(
        f"\nMean training F1-score: "
        f"{cv_results['mean_train_f1'][best_index]:.4%}"
    )

    print(
        f"F1 standard deviation: "
        f"{cv_results['std_test_f1'][best_index] * 100:.4f} "
        f"percentage points"
    )

    print("\nDecision threshold optimization:")

    best_threshold, best_threshold_f1 = optimize_threshold(
        grid_search.best_estimator_,
        X_train_ml,
        y_train,
        cv
    )

    print(f"Optimal threshold: {best_threshold:.2f}")
    print(f"Best mean validation F1: {best_threshold_f1:.4%}")

    print(
        f"F1 improvement: "
        f"{(best_threshold_f1 - grid_search.best_score_) * 100:.4f} "
        f"percentage points"
    )

