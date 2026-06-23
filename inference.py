import pandas as pd
import joblib
import subprocess
import os

BUCKET_NAME = "iris-mlops-21f1004275"

# Get latest artifact folder
result = subprocess.check_output(
    [
        "gcloud",
        "storage",
        "ls",
        f"gs://{BUCKET_NAME}/artifacts/"
    ]
)

folders = result.decode().strip().split("\n")

latest_folder = sorted(folders)[-1]

print("Using:", latest_folder)

os.makedirs("inference_tmp", exist_ok=True)

subprocess.run(
    [
        "gcloud",
        "storage",
        "cp",
        "-r",
        latest_folder,
        "inference_tmp/"
    ],
    check=True
)

folder_name = latest_folder.rstrip("/").split("/")[-1]

artifact_dir = f"inference_tmp/{folder_name}"

model = joblib.load(
    f"{artifact_dir}/model.pkl"
)

X_test = pd.read_csv(
    f"{artifact_dir}/X_test.csv"
)

preds = model.predict(X_test)

print("Predictions")

print(preds[:10])