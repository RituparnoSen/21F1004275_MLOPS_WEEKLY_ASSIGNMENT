# Week 1 MLOps Assignment

## Project
IRIS Classification Pipeline on Vertex AI

## Components
- Vertex AI Workbench
- Google Cloud Storage
- Random Forest Classifier

## Files
- train.py
- inference.py

## Artifact Storage
Artifacts are stored in GCS with timestamp-based folders.

## Bucket
iris-mlops-21f1004275

## Optional Task 6 - Multiple Data Versions

The training pipeline was executed on multiple versions of the IRIS dataset provided in the course repository.

| Dataset Version | Number of Samples | Accuracy |
| --------------- | ----------------- | -------- |
| Raw Dataset     | 150               | 0.9000   |
| Version 1       | 101               | 0.9524   |
| Version 2       | 49                | 1.0000   |

The results demonstrate how model performance can vary across different dataset versions and sample sizes. Smaller datasets may produce higher accuracy due to simpler evaluation sets and reduced variability.

