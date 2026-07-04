# Week 2 - Integrating DVC into the IRIS Pipeline

## Objective

This assignment demonstrates how Data Version Control (DVC) can be integrated into a machine learning pipeline to version datasets and model artifacts while using Git for source code versioning and Google Cloud Storage (GCS) as the remote backend.

## Project Structure

```
week_2/
│
├── .dvc/
├── .dvcignore
├── data/
│   └── iris.csv
├── artifacts/
│   └── model.pkl
├── data.dvc
├── artifacts.dvc
├── train.py
├── requirements.txt
└── README.md
```

## Technologies Used

* Python 3.12
* Scikit-learn
* Pandas
* Joblib
* Git
* DVC
* Google Cloud Storage (GCS)

## DVC Workflow

### 1. Initialize DVC

```bash
dvc init
```

### 2. Configure GCS Remote

```bash
dvc remote add -d storage gs://iris-mlops-21f1004275/dvc-storage
```

### 3. Track Dataset

```bash
dvc add data
```

### 4. Train Model

```bash
python train.py
```

### 5. Track Model

```bash
dvc add artifacts
```

### 6. Push Data and Models

```bash
dvc push
```

## Dataset Versions

Three dataset iterations were created during this assignment:

| Version   | Rows |
| --------- | ---: |
| Version 1 |  150 |
| Version 2 |  180 |
| Version 3 |  210 |

Each dataset version was committed to Git using DVC pointer files, while the actual data and model artifacts were stored in Google Cloud Storage.

## Switching Between Versions

Older versions can be restored using Git together with DVC.

```bash
git checkout <commit_hash>
dvc checkout
```

To return to the latest version:

```bash
git checkout week_2
dvc checkout
```

## Running the Project

Train the model using:

```bash
python train.py
```

The trained model is saved to:

```
artifacts/model.pkl
```

## Repository

* Branch: `week_2`
* Data and model artifacts are versioned using DVC.
* Source code is versioned using Git.
* Remote storage is configured using Google Cloud Storage.
