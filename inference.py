import joblib

from feast import FeatureStore

# -----------------------------
# Load trained model
# -----------------------------
model = joblib.load("artifacts/model.pkl")

# -----------------------------
# Connect to Feast
# -----------------------------
store = FeatureStore(repo_path="feature_repo/feature_repo")

# -----------------------------
# Choose sample IDs
# -----------------------------
sample_ids = [0, 50, 100]

# -----------------------------
# Fetch features from ONLINE store
# -----------------------------
online_features = store.get_online_features(
    features=[
        "iris_features:sepal length (cm)",
        "iris_features:sepal width (cm)",
        "iris_features:petal length (cm)",
        "iris_features:petal width (cm)",
        "iris_features:target",
    ],
    entity_rows=[
        {"sample_id": sid}
        for sid in sample_ids
    ],
).to_dict()

# -----------------------------
# Display retrieved features
# -----------------------------
print("\nRetrieved Features from Feast Online Store:\n")

for i, sid in enumerate(sample_ids):

    import pandas as pd

    features_df = pd.DataFrame(
        [{
            "sepal length (cm)": online_features["sepal length (cm)"][i],
            "sepal width (cm)": online_features["sepal width (cm)"][i],
            "petal length (cm)": online_features["petal length (cm)"][i],
            "petal width (cm)": online_features["petal width (cm)"][i],
        }]
    )

    prediction = model.predict(features_df)[0]

    actual = online_features["target"][i]

    print(f"Sample ID : {sid}")
    print(f"Prediction: {prediction}")
    print(f"Actual    : {actual}")
    print("-" * 40)