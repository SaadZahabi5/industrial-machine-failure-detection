import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "ai4i2020.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


def load_and_prepare_data():

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    # Select input features
    input_features = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    X = df[input_features]
    y = df["Machine failure"]

    # Stratified train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Product type encoding
    type_mapping = {
        "L": 0,
        "M": 1,
        "H": 2
    }

    X_train_ml = X_train.copy()
    X_test_ml = X_test.copy()

    X_train_ml["Type"] = X_train_ml["Type"].map(type_mapping)
    X_test_ml["Type"] = X_test_ml["Type"].map(type_mapping)

    return X_train, X_test, X_train_ml, X_test_ml, y_train, y_test

if __name__ == "__main__":

    X_train, X_test, X_train_ml, X_test_ml, y_train, y_test = load_and_prepare_data()

    print("Training input dimensions:", X_train.shape)
    print("Testing input dimensions:", X_test.shape)

    print("\nTraining class distribution:")
    print(y_train.value_counts())

    print("\nTesting class distribution:")
    print(y_test.value_counts())

    print("\nEncoded training features:")
    print(X_train_ml.head())