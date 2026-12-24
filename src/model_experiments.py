import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
    GridSearchCV,
    learning_curve
)

from sklearn.metrics import f1_score

from preprocessing import load_and_prepare_data

from machine_learning import (
    train_forest,
    predict_failure,
    THRESHOLD
)

from terminal import section, subsection, show_table


# Initial hyperparameter investigation.
INITIAL_PARAMETER_GRID = {
    "n_estimators": [50, 100, 200],
    "max_depth": [5, 10, None],
    "min_samples_leaf": [1, 5],
    "max_features": ["sqrt"],
    "class_weight": [None, "balanced"]
}


# Extended investigation of feature selection and class weighting.
EXTENDED_PARAMETER_GRID = {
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


# Evaluate a Random Forest using stratified cross-validation.
def evaluate_baseline(model, X_train, y_train, cv):

    results = cross_validate(
        estimator=model,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=["accuracy", "precision", "recall", "f1"],
        return_train_score=True,
        n_jobs=-1
    )

    return results


# Display individual fold scores and mean cross-validation metrics.
def display_baseline_results(results):

    subsection("Individual Fold F1-Scores")

    for i, score in enumerate(results["test_f1"], start=1):

        print(f"Fold {i}: {score:.4%}")

    subsection("Mean Validation Performance")

    for metric in ["accuracy", "precision", "recall", "f1"]:

        mean_score = results[f"test_{metric}"].mean()

        print(f"{metric.capitalize():<25} {mean_score:.4%}")

    subsection("Generalization Analysis")

    training_f1 = results["train_f1"].mean()

    validation_f1 = results["test_f1"].mean()

    gap = (training_f1 - validation_f1) * 100

    std_f1 = results["test_f1"].std() * 100

    print(f"{'Training F1-score':<25} {training_f1:.4%}")
    print(f"{'Validation F1-score':<25} {validation_f1:.4%}")
    print(f"{'Generalization gap':<25} {gap:.4f} pp")
    print(f"{'F1 standard deviation':<25} {std_f1:.4f} pp")


# Optimize the decision threshold using out-of-fold probabilities.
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


# Find the best Random Forest configuration using a supplied parameter grid.
def optimize_model(model, X_train, y_train, cv, parameter_grid):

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


# Display the best hyperparameters and cross-validation performance.
def display_optimization_results(grid_search):

    subsection("Best Hyperparameters")

    for parameter, value in grid_search.best_params_.items():

        print(f"{parameter:<25} {value}")

    best_index = grid_search.best_index_
    cv_results = grid_search.cv_results_

    subsection("Mean Validation Performance")

    for metric in ["accuracy", "precision", "recall", "f1"]:

        score = cv_results[f"mean_test_{metric}"][best_index]

        print(f"{metric.capitalize():<25} {score:.4%}")

    subsection("Generalization Analysis")

    training_f1 = cv_results["mean_train_f1"][best_index]

    validation_f1 = grid_search.best_score_

    gap = (training_f1 - validation_f1) * 100

    std_f1 = cv_results["std_test_f1"][best_index] * 100

    print(f"{'Training F1-score':<25} {training_f1:.4%}")
    print(f"{'Validation F1-score':<25} {validation_f1:.4%}")
    print(f"{'Generalization gap':<25} {gap:.4f} pp")
    print(f"{'F1 standard deviation':<25} {std_f1:.4f} pp")


# Calculate and rank impurity-based feature importance
def analyze_feature_importance(model, X):

    importance = pd.Series(
        model.feature_importances_,
        index=X.columns
    )

    return importance.sort_values(ascending=False)


# Calculate F1-score using the project's selected decision threshold.
def threshold_f1_score(model, X, y):

    predictions = predict_failure(model, X)

    return f1_score(y, predictions)


# Investigate generalization performance across increasing training sizes.
def analyze_learning_curve(model, X, y, cv):

    sizes, train_scores, validation_scores = learning_curve(
        estimator=model,
        X=X,
        y=y,
        cv=cv,
        train_sizes=np.linspace(0.2, 1.0, 5),
        scoring=threshold_f1_score,
        shuffle=True,
        random_state=42,
        n_jobs=-1
    )

    return pd.DataFrame({
        "Training size": sizes,
        "Training F1 (%)": train_scores.mean(axis=1) * 100,
        "Validation F1 (%)": validation_scores.mean(axis=1) * 100
    })


# Investigate the effect of tree depth and minimum leaf size on overfitting.
def optimize_regularization(model, X_train, y_train, cv):

    parameter_grid = {
        "max_depth": [6, 10, 15, None],
        "min_samples_leaf": [1, 2, 4, 8]
    }

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=parameter_grid,
        scoring=threshold_f1_score,
        refit=True,
        cv=cv,
        return_train_score=True,
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    return grid_search


# Measure the structural complexity of a trained Random Forest.
def analyze_model_complexity(model):

    depths = []
    nodes = []
    leaves = []

    for tree in model.estimators_:

        depths.append(tree.get_depth())

        nodes.append(tree.tree_.node_count)

        leaves.append(tree.get_n_leaves())

    return {
        "Number of trees": len(model.estimators_),
        "Average depth": np.mean(depths),
        "Maximum depth": max(depths),
        "Total nodes": sum(nodes),
        "Total leaves": sum(leaves)
    }


# Summarize validation F1-score progression across all experiments.
def create_experiment_summary(
    unweighted_results,
    balanced_results,
    initial_search,
    extended_search,
    threshold_f1,
    regularized_f1
):

    experiments = {
        "Unweighted Random Forest":
            unweighted_results["test_f1"].mean(),

        "Balanced Random Forest":
            balanced_results["test_f1"].mean(),

        "Initial hyperparameter search":
            initial_search.best_score_,

        "Extended hyperparameter search":
            extended_search.best_score_,

        "Decision threshold optimization":
            threshold_f1,

        "Selected regularized model":
            regularized_f1
    }

    summary = pd.DataFrame({
        "Experiment": list(experiments.keys()),
        "Validation F1 (%)": np.array(
            list(experiments.values())
        ) * 100
    })

    summary["Change (pp)"] = summary["Validation F1 (%)"].diff()

    return summary


# Organize regularization results and calculate generalization gaps.
def create_regularization_table(grid_search):

    results = grid_search.cv_results_

    table = pd.DataFrame({
        "Max depth": results["param_max_depth"],
        "Min leaf": results["param_min_samples_leaf"],
        "Training F1 (%)": results["mean_train_score"] * 100,
        "Validation F1 (%)": results["mean_test_score"] * 100
    })

    table["Gap (pp)"] = (
        table["Training F1 (%)"]
        - table["Validation F1 (%)"]
    )

    return table.sort_values(
        "Validation F1 (%)",
        ascending=False
    )


# Execute the Random Forest development and optimization experiments.
def main():

    # Load the training dataset.
    _, _, X_train_ml, _, y_train, _ = load_and_prepare_data()

    # Define reproducible stratified cross-validation partitions.
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # Construct the original unweighted Random Forest.
    unweighted_model = RandomForestClassifier(
        n_estimators=100,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        bootstrap=True,
        class_weight=None,
        random_state=42
    )

    # Evaluate the unweighted baseline.
    section("UNWEIGHTED RANDOM FOREST BASELINE")

    unweighted_results = evaluate_baseline(
        unweighted_model,
        X_train_ml,
        y_train,
        cv
    )

    display_baseline_results(unweighted_results)

    # Construct the balanced Random Forest.
    balanced_model = RandomForestClassifier(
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

    # Evaluate the balanced baseline.
    section("BALANCED RANDOM FOREST BASELINE")

    balanced_results = evaluate_baseline(
        balanced_model,
        X_train_ml,
        y_train,
        cv
    )

    display_baseline_results(balanced_results)

    # Investigate tree count, depth, leaf size and class weighting.
    section("INITIAL HYPERPARAMETER OPTIMIZATION")

    initial_search = optimize_model(
        balanced_model,
        X_train_ml,
        y_train,
        cv,
        INITIAL_PARAMETER_GRID
    )

    display_optimization_results(initial_search)

    # Investigate candidate feature counts and additional class weights.
    section("EXTENDED HYPERPARAMETER OPTIMIZATION")

    extended_search = optimize_model(
        balanced_model,
        X_train_ml,
        y_train,
        cv,
        EXTENDED_PARAMETER_GRID
    )

    display_optimization_results(extended_search)

    # Optimize the classification threshold using out-of-fold predictions.
    section("DECISION THRESHOLD OPTIMIZATION")

    best_threshold, best_threshold_f1 = optimize_threshold(
        extended_search.best_estimator_,
        X_train_ml,
        y_train,
        cv
    )

    threshold_improvement = (
        best_threshold_f1 - extended_search.best_score_
    ) * 100

    subsection("Threshold Optimization Results")

    print(f"{'Default threshold':<30} {0.50:.2f}")
    print(f"{'Optimal threshold':<30} {best_threshold:.2f}")
    print(f"{'Original validation F1':<30} {extended_search.best_score_:.4%}")
    print(f"{'Optimized validation F1':<30} {best_threshold_f1:.4%}")
    print(f"{'F1 improvement':<30} {threshold_improvement:.4f} pp")

    # Investigate the effect of training dataset size on generalization.
    section("LEARNING CURVE ANALYSIS")

    learning_results = analyze_learning_curve(
        extended_search.best_estimator_,
        X_train_ml,
        y_train,
        cv
    )

    subsection("Training and Validation Performance")

    show_table(learning_results)

    # Investigate the effect of regularization on generalization.
    section("REGULARIZATION INVESTIGATION")

    regularization_search = optimize_regularization(
        extended_search.best_estimator_,
        X_train_ml,
        y_train,
        cv
    )

    regularization_table = create_regularization_table(
        regularization_search
    )

    subsection("Regularization Performance Comparison")

    show_table(regularization_table)

    # Retrieve the selected regularized configuration.
    selected_row = regularization_table[
        (regularization_table["Max depth"] == 15) &
        (regularization_table["Min leaf"] == 2)
    ]

    regularized_f1 = (
        selected_row["Validation F1 (%)"].item() / 100
    )

    # Compare unrestricted and regularized model complexity.
    section("MODEL SELECTION AND COMPLEXITY ANALYSIS")

    unrestricted_model = extended_search.best_estimator_

    regularized_model = train_forest(
        X_train_ml,
        y_train,
        regularized=True
    )

    unrestricted_complexity = analyze_model_complexity(
        unrestricted_model
    )

    regularized_complexity = analyze_model_complexity(
        regularized_model
    )

    complexity_table = pd.DataFrame({
        "Unrestricted RF": unrestricted_complexity,
        "Regularized RF": regularized_complexity
    })

    subsection("Structural Complexity Comparison")

    show_table(complexity_table, index=True)

    # Calculate the relative reduction in decision tree nodes.
    original_nodes = unrestricted_complexity["Total nodes"]

    selected_nodes = regularized_complexity["Total nodes"]

    node_reduction = (
        (original_nodes - selected_nodes) / original_nodes
    )

    validation_difference = (
        regularized_f1 - best_threshold_f1
    ) * 100

    subsection("Model Selection Trade-off")

    print(f"{'Node reduction':<30} {node_reduction:.4%}")

    print(
        f"{'Validation F1 difference':<30} "
        f"{validation_difference:.4f} pp"
    )

    # Compare feature importance between both Random Forest configurations.
    section("FEATURE IMPORTANCE ANALYSIS")

    unrestricted_importance = analyze_feature_importance(
        unrestricted_model,
        X_train_ml
    )

    regularized_importance = analyze_feature_importance(
        regularized_model,
        X_train_ml
    )

    importance_table = pd.DataFrame({
        "Unrestricted RF (%)": unrestricted_importance * 100,
        "Regularized RF (%)": regularized_importance * 100
    })

    importance_table = importance_table.sort_values(
        "Regularized RF (%)",
        ascending=False
    )

    subsection("Impurity-Based Feature Importance")

    show_table(importance_table, index=True)

        # Summarize the complete Random Forest development history.
    section("MODEL DEVELOPMENT SUMMARY")

    experiment_summary = create_experiment_summary(
        unweighted_results,
        balanced_results,
        initial_search,
        extended_search,
        best_threshold_f1,
        regularized_f1
    )

    subsection("Validation F1-Score Progression")

    print(
        experiment_summary.to_string(
            index=False,
            float_format="{:.4f}".format,
            na_rep="-"
        )
    )

    # Display the final model selection decision.
    subsection("Final Model Selection")

    print("Selected model: Regularized Random Forest")
    print(f"Maximum depth: {regularized_model.max_depth}")
    print(f"Minimum leaf size: {regularized_model.min_samples_leaf}")
    print(f"Decision threshold: {THRESHOLD:.2f}")
    print(f"Validation F1-score: {regularized_f1:.4%}")

    print("\nSelection principle: Occam's razor")

    print(
        "The regularized model was selected for its lower structural\n"
        "complexity and comparable validation performance."
    )

if __name__ == "__main__":
    main()
