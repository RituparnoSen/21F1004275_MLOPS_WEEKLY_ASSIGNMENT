import pandas as pd
from feast import FeatureStore

store = FeatureStore(repo_path="feature_repo/feature_repo")

entity_df = pd.read_parquet("feature_repo/feature_repo/data/iris.parquet")[
    ["sample_id", "event_timestamp"]
]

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

print(training_df.head())
print(training_df.columns)
print(f"Rows: {len(training_df)}")