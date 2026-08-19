import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

from fairlearn.metrics import MetricFrame


RANDOM_SEED = 42

FEATURE_COLUMNS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

TARGET_COLUMN = "target"
SENSITIVE_COLUMN = "location"


# Load data
train_df = pd.read_csv("data/iris_train.csv")
test_df = pd.read_csv("data/iris_test.csv")

# IMPORTANT:
# location is intentionally NOT included in the model features.
X_train = train_df[FEATURE_COLUMNS]
y_train = train_df[TARGET_COLUMN]

X_test = test_df[FEATURE_COLUMNS]
y_test = test_df[TARGET_COLUMN]

sensitive_features = test_df[SENSITIVE_COLUMN]


# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=RANDOM_SEED,
)

model.fit(X_train, y_train)

# Generate predictions
y_pred = model.predict(X_test)


# Overall metrics
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0,
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0,
)


print("=" * 60)
print("IRIS FAIRNESS ANALYSIS")
print("=" * 60)

print("\nOverall Metrics")
print("-" * 60)
print(f"Accuracy :  {accuracy:.4f}")
print(f"Precision:  {precision:.4f}")
print(f"Recall   :  {recall:.4f}")


# Fairlearn MetricFrame
metric_frame = MetricFrame(
    metrics={
        "accuracy": accuracy_score,
        "precision": lambda y_true, y_pred: precision_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0,
        ),
        "recall": lambda y_true, y_pred: recall_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0,
        ),
    },
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=sensitive_features,
)


print("\nMetrics by Location")
print("-" * 60)
print(metric_frame.by_group)


print("\nPerformance Gaps")
print("-" * 60)
print("Difference between highest and lowest group metric:")

for metric in ["accuracy", "precision", "recall"]:
    gap = (
        metric_frame.by_group[metric].max()
        - metric_frame.by_group[metric].min()
    )
    print(f"{metric.capitalize():10s}: {gap:.4f}")


print("\nOverall MetricFrame Metrics")
print("-" * 60)
print(metric_frame.overall)
