import pandas as pd
import pytest
from pathlib import Path

DATA_PATH = Path("data/iris.csv")


@pytest.fixture
def iris_df():
    """Load the IRIS dataset."""
    return pd.read_csv(DATA_PATH)


def test_dataset_exists():
    """Dataset file should exist."""
    assert DATA_PATH.exists()


def test_dataset_shape(iris_df):
    """Dataset should contain 150 rows and 5 columns."""
    assert iris_df.shape == (150, 5)


def test_expected_columns(iris_df):
    """Dataset should contain the expected columns."""
    expected = [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
        "target",
    ]

    assert list(iris_df.columns) == expected


def test_missing_values(iris_df):
    """Dataset should not contain missing values."""
    assert iris_df.isnull().sum().sum() == 0


def test_feature_types(iris_df):
    """Feature columns should all be numeric."""
    feature_columns = iris_df.columns[:-1]

    for column in feature_columns:
        assert pd.api.types.is_numeric_dtype(iris_df[column])


def test_target_classes(iris_df):
    """Target values should be exactly {0,1,2}."""
    assert set(iris_df["target"].unique()) == {0, 1, 2}


def test_feature_ranges(iris_df):
    """Features should lie within reasonable biological ranges."""

    assert iris_df["sepal length (cm)"].between(4.0, 8.0).all()
    assert iris_df["sepal width (cm)"].between(2.0, 5.0).all()
    assert iris_df["petal length (cm)"].between(1.0, 7.0).all()
    assert iris_df["petal width (cm)"].between(0.0, 3.0).all()
