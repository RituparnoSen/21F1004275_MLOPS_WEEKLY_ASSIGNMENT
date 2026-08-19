# MLOps Week 9 — Explainability, Fairness, and Drift in the IRIS Pipeline

## Overview

This assignment extends the IRIS machine learning pipeline with:

- Fairness evaluation using Fairlearn
- Model explainability using SHAP
- Data drift detection using statistical tests
- ML governance through a model card

The classifier is a Random Forest trained on the four original IRIS features. A randomly generated `location` attribute is used only as a sensitive attribute for fairness analysis and is not used for model training.

---

## 1. Dataset Preparation

The original IRIS dataset contains four input features:

- `sepal length (cm)`
- `sepal width (cm)`
- `petal length (cm)`
- `petal width (cm)`

The target contains three classes:

| Target | Class |
|---:|---|
| 0 | Setosa |
| 1 | Versicolor |
| 2 | Virginica |

A binary `location` attribute with values `0` and `1` was randomly assigned to every sample using random seed `42`.

### Location Distribution

Training dataset:

| Location | Samples |
|---:|---:|
| 0 | 57 |
| 1 | 63 |

Test dataset:

| Location | Samples |
|---:|---:|
| 0 | 14 |
| 1 | 16 |

The `location` attribute is used only for fairness analysis and is excluded from model training.

Data preparation is performed by `prepare_data.py`.

---

## 2. Model Training

A Random Forest Classifier is used for the IRIS classification task.

### Model Parameters

| Parameter | Value |
|---|---:|
| Algorithm | Random Forest Classifier |
| Number of estimators | 100 |
| Random seed | 42 |

Only the four original IRIS features are used as predictors.

The `location` attribute is not included as a predictor.

---

## 3. Fairness Analysis

Fairness is evaluated using Fairlearn's `MetricFrame`.

The following metrics are calculated overall and separately for location groups `0` and `1`:

- Accuracy
- Weighted Precision
- Weighted Recall

### Overall Performance

| Metric | Score |
|---|---:|
| Accuracy | 0.9000 |
| Precision | 0.9024 |
| Recall | 0.9000 |

### Performance by Location

| Metric | Location 0 | Location 1 |
|---|---:|---:|
| Accuracy | 0.8571 | 0.9375 |
| Precision | 0.8980 | 0.9464 |
| Recall | 0.8571 | 0.9375 |

### Performance Gaps

| Metric | Gap |
|---|---:|
| Accuracy | 0.0804 |
| Precision | 0.0485 |
| Recall | 0.0804 |

The `location` attribute was randomly assigned and was not used during training. Therefore, the observed differences between groups should not automatically be interpreted as evidence of systematic discrimination.

The test dataset contains only 30 samples, so subgroup metrics can naturally vary because of sampling effects.

Fairness analysis is implemented in `fairness.py`.

---

## 4. SHAP Explainability

SHAP TreeExplainer is used to explain the Random Forest predictions.

A full-dataset SHAP analysis is performed for all three classes:

- Class 0 — Setosa
- Class 1 — Versicolor
- Class 2 — Virginica

The generated plots are stored in `shap_plots/`.

### Virginica Analysis

For Virginica (class 2), the mean absolute SHAP values are:

| Feature | Mean Absolute SHAP |
|---|---:|
| Petal length (cm) | 0.2049 |
| Petal width (cm) | 0.1970 |
| Sepal length (cm) | 0.0352 |
| Sepal width (cm) | 0.0061 |

Petal length and petal width are the two most influential features for Virginica predictions.

A positive SHAP value indicates that a feature pushes the prediction toward Virginica, while a negative value pushes it away.

In the SHAP summary plot:

- The right side represents positive SHAP values and pushes toward Virginica.
- The left side represents negative SHAP values and pushes away from Virginica.
- Red indicates a high feature value.
- Blue indicates a low feature value.

The Virginica plot shows that high petal length and high petal width values generally provide strong evidence toward a Virginica prediction.

SHAP analysis is implemented in `shap_analysis.py`.

---

## 5. Data Drift Detection

A simulated production dataset was created to demonstrate data drift.

The production feature distributions were intentionally shifted as follows:

| Feature | Production Change |
|---|---:|
| Petal length (cm) | +0.8 |
| Petal width (cm) | +0.3 |
| Sepal length (cm) | No change |
| Sepal width (cm) | No change |

The simulated production dataset is stored at:

`data/iris_production_drifted.csv`

### Kolmogorov-Smirnov Test

The two-sample Kolmogorov-Smirnov test was used to compare the training and production distributions.

A significance threshold of `0.05` was used:

- `p-value < 0.05` → Drift detected
- `p-value >= 0.05` → No statistically significant drift detected

### Results

| Feature | KS Statistic | P-value | Drift |
|---|---:|---:|---|
| Sepal length (cm) | 0.1167 | 0.879933 | No |
| Sepal width (cm) | 0.1833 | 0.370345 | No |
| Petal length (cm) | 0.3417 | 0.005980 | Yes |
| Petal width (cm) | 0.3167 | 0.013664 | Yes |

Statistically significant drift was detected in petal length and petal width.

This is particularly relevant because these two features were also the most important features for Virginica predictions according to the SHAP analysis.

### Data Drift vs Concept Drift

Data drift means that the distribution of input features changes over time.

Concept drift is different: it occurs when the relationship between the input features and the target changes.

The current experiment detects data drift only. Concept drift would require production ground-truth labels and monitoring of model performance or the feature-to-target relationship over time.

Drift analysis is implemented in `drift_analysis.py`.

The statistical results are stored in `drift_results.csv`.

Distribution plots are stored in `drift_plots/`.

---

## 6. Model Governance

A model card is provided in `model_card.md`.

The model card documents:

- Intended use
- Training data
- Model configuration
- Overall performance
- Fairness results
- Explainability findings
- Drift results
- Known limitations
- Fairness considerations

---

## 7. Project Structure

```text
week_9/
├── data/
│   ├── iris_train_clean.csv
│   ├── iris_test_clean.csv
│   ├── iris_train.csv
│   ├── iris_test.csv
│   └── iris_production_drifted.csv
│
├── drift_plots/
│   ├── petal_length_cm.png
│   ├── petal_width_cm.png
│   ├── sepal_length_cm.png
│   └── sepal_width_cm.png
│
├── shap_plots/
│   ├── shap_summary_class_0.png
│   ├── shap_summary_class_1.png
│   └── shap_summary_class_2.png
│
├── prepare_data.py
├── fairness.py
├── shap_analysis.py
├── drift_analysis.py
├── drift_results.csv
├── model_card.md
└── README.md
## 8. Key Conclusions

1. The model achieved 90% accuracy on the test dataset.

2. Fairlearn identified measurable differences in performance between the two randomly assigned location groups.

3. The fairness differences should be interpreted cautiously because the sensitive attribute was randomly assigned and the test dataset is small.

4. SHAP showed that petal length and petal width are the strongest contributors to Virginica predictions.

5. Statistical drift detection identified significant drift in petal length and petal width in the simulated production dataset.

6. Data drift does not automatically imply concept drift or degraded model accuracy.

7. The model card documents the model's intended use, performance, fairness considerations, explainability results, drift findings, and limitations.
