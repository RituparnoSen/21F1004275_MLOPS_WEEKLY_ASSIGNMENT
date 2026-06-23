import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from datetime import datetime
import os
import subprocess

BUCKET_NAME = "iris-mlops-21f1004275"

# Read data from GCS
df = pd.read_csv(
    f"gs://{BUCKET_NAME}/data/iris.csv"
)

# Split features and target
X = df.drop("species", axis=1)
y = df["species"]

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate
preds = model.predict(X_test)

accuracy = accuracy_score(y_test, preds)

print(f"Accuracy: {accuracy}")

# Timestamp folder
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

local_dir = f"artifacts/{timestamp}"

os.makedirs(local_dir, exist_ok=True)

# Save artifacts
joblib.dump(model, f"{local_dir}/model.pkl")

X_test.to_csv(f"{local_dir}/X_test.csv", index=False)

y_test.to_csv(f"{local_dir}/y_test.csv", index=False)

with open(f"{local_dir}/metrics.txt", "w") as f:
    f.write(f"accuracy={accuracy}")

# Upload to GCS
subprocess.run(
    [
        "gcloud",
        "storage",
        "cp",
        "--recursive",
        local_dir,
        f"gs://{BUCKET_NAME}/artifacts/"
    ],
    check=True
)

print("Artifacts uploaded")