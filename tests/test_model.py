import joblib
import pandas as pd

from feast import FeatureStore

from sklearn.metrics import accuracy_score, precision_score
from sklearn.model_selection import train_test_split


MODEL_PATH = "artifacts/model.pkl"


def load_test_data():
    """Retrieve historical features from Feast."""

    store = FeatureStore(repo_path="feature_repo/feature_repo")

    entity_df = pd.read_parquet(
        "feature_repo/feature_repo/data/iris.parquet"
    )[["sample_id", "event_timestamp"]]

    df = store.get_historical_features(
        entity_df=entity_df,
        features=[
            "iris_features:sepal length (cm)",
            "iris_features:sepal width (cm)",
            "iris_features:petal length (cm)",
            "iris_features:petal width (cm)",
            "iris_features:target",
        ],
    ).to_df()

    X = df[
        [
            "sepal length (cm)",
            "sepal width (cm)",
            "petal length (cm)",
            "petal width (cm)",
        ]
    ]

    y = df["target"]

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )


def test_model_exists():
    """Verify trained model exists."""
    import os

    assert os.path.exists(MODEL_PATH)


def test_model_accuracy():
    """Accuracy should remain above 95%."""

    model = joblib.load(MODEL_PATH)

    _, X_test, _, y_test = load_test_data()

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    assert accuracy >= 0.95


def test_model_precision():
    """Precision should remain above 95%."""

    model = joblib.load(MODEL_PATH)

    _, X_test, _, y_test = load_test_data()

    predictions = model.predict(X_test)

    precision = precision_score(
        y_test,
        predictions,
        average="macro",
    )

    assert precision >= 0.95


def test_prediction_shape():
    """Prediction count should equal test samples."""

    model = joblib.load(MODEL_PATH)

    _, X_test, _, _ = load_test_data()

    predictions = model.predict(X_test)

    assert len(predictions) == len(X_test)
