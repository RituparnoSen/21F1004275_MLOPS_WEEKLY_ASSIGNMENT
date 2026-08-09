import os

import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


RANDOM_SEED = 42

DATA_DIR = "week_8/data"

FEATURE_COLUMNS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

TARGET_COLUMN = "target"

EXPERIMENT_NAME = "IRIS_MLSecOps_Poisoning"


def load_data(train_file):
    train_path = os.path.join(DATA_DIR, train_file)
    test_path = os.path.join(DATA_DIR, "iris_test_clean.csv")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN]

    return X_train, y_train, X_test, y_test


def run_experiment(poisoning_level, train_file):
    X_train, y_train, X_test, y_test = load_data(train_file)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_SEED,
    )

    with mlflow.start_run(
        run_name=f"iris_{poisoning_level}_poisoned"
    ):

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(
            y_test,
            predictions,
        )

        precision = precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )

        recall = recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )

        # Log poisoning level and model parameters.
        mlflow.log_param(
            "poisoning_level",
            poisoning_level,
        )

        mlflow.log_param(
            "n_estimators",
            100,
        )

        mlflow.log_param(
            "random_seed",
            RANDOM_SEED,
        )

        # Log evaluation metrics.
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

        # Log the trained model.
        mlflow.sklearn.log_model(
            model,
            name="model",
        )

        print(f"\nPoisoning level: {poisoning_level}")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")


def main():

    mlflow.set_experiment(EXPERIMENT_NAME)

    experiments = [
        ("0%", "iris_train_clean.csv"),
        ("5%", "iris_train_poisoned_5.csv"),
        ("10%", "iris_train_poisoned_10.csv"),
        ("50%", "iris_train_poisoned_50.csv"),
    ]

    print("=" * 60)
    print("IRIS MLSecOps - Data Poisoning Experiments")
    print("=" * 60)

    for poisoning_level, train_file in experiments:
        run_experiment(
            poisoning_level,
            train_file,
        )

    print("\n" + "=" * 60)
    print("All MLflow experiments completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
