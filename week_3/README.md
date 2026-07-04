# Week 3 - Integrating Feast Feature Store into IRIS Pipeline

## Objective
Integrate Feast into the IRIS ML pipeline to eliminate training-serving skew.

## Project Structure

week_3/
├── train.py
├── inference.py
├── feature_repo/
├── artifacts/
├── data/

## Workflow

IRIS Dataset
      ↓
Feature Store (Feast)
      ↓
Offline Store → Training
      ↓
Online Store → Inference

## Steps Performed

1. Initialized Feast Feature Repository
2. Created Entity, FileSource and FeatureView
3. Applied feature definitions
4. Materialized features
5. Trained model using Feast Offline Store
6. Performed inference using Feast Online Store

## Results

Training Accuracy: 97.62%

Inference Results

Sample 0 → Prediction = 0
Sample 50 → Prediction = 1
Sample 100 → Prediction = 2

## Conclusion

This assignment successfully integrates Feast into the IRIS machine learning pipeline. Unlike the previous implementation where the model directly accessed the dataset, the pipeline now retrieves features through Feast for both training and inference. This creates a production-oriented workflow where feature engineering is centralized, reusable and consistent across the entire ML lifecycle.