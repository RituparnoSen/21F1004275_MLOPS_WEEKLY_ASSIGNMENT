import pandas as pd
import joblib

from feast import FeatureStore

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# ------------------------------------
# Connect to Feast Feature Store
# ------------------------------------
store = FeatureStore(repo_path="feature_repo/feature_repo")

# ------------------------------------
# Retrieve historical features
# ------------------------------------
entity_df = pd.read_parquet(
    "feature_repo/feature_repo/data/iris.parquet"
)[["sample_id", "event_timestamp"]]

training_df = store.get_historical_features(
    entity_df=entity_df,
    features=[
        "iris_features:sepal length (cm)",
        "iris_features:sepal width (cm)",
        "iris_features:petal length (cm)",
        "iris_features:petal width (cm)",
        "iris_features:target",
    ],
).to_df()

print(f"Retrieved {len(training_df)} rows from Feast Offline Store")

# ------------------------------------
# Prepare training data
# ------------------------------------
X = training_df[
    [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
    ]
]

y = training_df["target"]

# ------------------------------------
# Train/Test Split
# ------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# ------------------------------------
# Train Model
# ------------------------------------
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"Accuracy: {accuracy:.4f}")

# ------------------------------------
# Save Model
# ------------------------------------
joblib.dump(model, "artifacts/model.pkl")

print("Model saved to artifacts/model.pkl")