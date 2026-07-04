from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, Int64

# Entity

sample = Entity(
    name="sample",
    join_keys=["sample_id"],
    value_type=Int64,
)

# Data Source
iris_source = FileSource(
    name="iris_source",
    path="data/iris.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)

# Feature View
iris_features = FeatureView(
    name="iris_features",
    entities=[sample],
    ttl=timedelta(days=365),
    schema=[
        Field(name="sepal length (cm)", dtype=Float32),
        Field(name="sepal width (cm)", dtype=Float32),
        Field(name="petal length (cm)", dtype=Float32),
        Field(name="petal width (cm)", dtype=Float32),
        Field(name="target", dtype=Int64),
    ],
    source=iris_source,
    online=True,
)