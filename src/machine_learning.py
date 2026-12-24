from sklearn.ensemble import RandomForestClassifier


# Classification threshold selected through cross-validation.
THRESHOLD = 0.52


# Build either the regularized or unrestricted Random Forest.
def build_forest(*, regularized=True):

    model = RandomForestClassifier(
        n_estimators=50,
        criterion="gini",
        max_depth=15 if regularized else None,
        min_samples_split=2,
        min_samples_leaf=2 if regularized else 1,
        max_features=None,
        bootstrap=True,
        class_weight=None,
        random_state=42
    )

    return model


# Build and train a Random Forest using the supplied training data.
def train_forest(X_train, y_train, *, regularized=True):

    model = build_forest(regularized=regularized)

    model.fit(X_train, y_train)

    return model


# Generate binary predictions using the selected decision threshold.
def predict_failure(model, X, threshold=THRESHOLD):

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (probabilities > threshold).astype(int)

    return predictions