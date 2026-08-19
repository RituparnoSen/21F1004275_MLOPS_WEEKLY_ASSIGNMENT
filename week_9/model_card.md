# IRIS Classifier Model Card

## 1. Model Overview

This model is a Random Forest classifier trained to classify IRIS flowers into three species/classes:

- Class 0: Setosa
- Class 1: Versicolor
- Class 2: Virginica

The model uses the four standard IRIS measurements:

- Sepal length
- Sepal width
- Petal length
- Petal width

The `location` attribute was introduced for fairness evaluation only and was not used as a model feature.

## 2. Intended Use

The model is intended for educational demonstration of machine learning explainability, fairness evaluation, data drift detection, and ML governance.

It is not intended for real-world biological, medical, or other high-stakes decision making.

## 3. Training Data

The training dataset contains 120 IRIS samples:

- 40 samples from Class 0
- 40 samples from Class 1
- 40 samples from Class 2

A randomly assigned binary `location` attribute was added to each sample for fairness analysis.

Location distribution in the training data:

- Location 0: 57 samples
- Location 1: 63 samples

The location attribute was excluded from model training.

## 4. Model

Algorithm: Random Forest Classifier

Parameters:

- Number of trees: 100
- Random seed: 42

## 5. Overall Performance

Evaluation was performed on 30 test samples.

| Metric | Score |
|---|---:|
| Accuracy | 0.9000 |
| Weighted Precision | 0.9024 |
| Weighted Recall | 0.9000 |

## 6. Fairness Evaluation

Fairness was evaluated using Fairlearn's `MetricFrame` with `location` as the sensitive attribute.

| Metric | Location 0 | Location 1 |
|---|---:|---:|
| Accuracy | 0.8571 | 0.9375 |
| Precision | 0.8980 | 0.9464 |
| Recall | 0.8571 | 0.9375 |

Performance gaps:

- Accuracy gap: 0.0804
- Precision gap: 0.0485
- Recall gap: 0.0804

The location attribute was randomly assigned and was not used during training. Therefore, the observed subgroup differences should not automatically be interpreted as evidence of systematic discrimination. The relatively small test set can produce differences between groups by chance.

The fairness audit nevertheless demonstrates the importance of evaluating model performance separately across groups.

## 7. Explainability

SHAP was used with a TreeExplainer to generate full-dataset SHAP summary plots for all three classes.

For the Virginica class, the mean absolute SHAP importance was:

| Feature | Mean Absolute SHAP |
|---|---:|
| Petal length | 0.2049 |
| Petal width | 0.1970 |
| Sepal length | 0.0352 |
| Sepal width | 0.0061 |

Petal length and petal width are therefore the most influential features for Virginica predictions.

High values of petal length and petal width generally push predictions toward Virginica, while lower values generally push predictions away from Virginica.

## 8. Drift Monitoring

A simulated production dataset was created by shifting:

- Petal length by +0.8 cm
- Petal width by +0.3 cm

Drift was evaluated using the two-sample Kolmogorov-Smirnov test with a significance threshold of 0.05.

| Feature | KS Statistic | P-value | Drift |
|---|---:|---:|---|
| Sepal length | 0.1167 | 0.879933 | No |
| Sepal width | 0.1833 | 0.370345 | No |
| Petal length | 0.3417 | 0.005980 | Yes |
| Petal width | 0.3167 | 0.013664 | Yes |

Statistically significant data drift was detected in petal length and petal width.

Because these features are also highly influential for Virginica predictions, continued drift in production could potentially affect model behavior and should be monitored.

## 9. Limitations

- The dataset is small and is primarily intended for educational use.
- The location attribute is randomly generated and does not represent a real demographic attribute.
- Fairness results are based on only 30 test samples.
- Data drift was artificially introduced for demonstration purposes.
- Data drift does not by itself establish model performance degradation.
- Concept drift was not directly measured because this would require production ground-truth labels over time.
- The model has not been validated for real-world deployment.

## 10. Fairness and Governance Considerations

The sensitive `location` attribute is excluded from model training but retained for fairness auditing.

Future production monitoring should track:

- Performance across relevant demographic or protected groups
- Input data distributions
- Prediction distributions
- Model performance when ground-truth labels become available
- Changes in fairness metrics over time

The model should be periodically reviewed if significant drift or subgroup performance degradation is detected.

## 11. Summary

This model demonstrates a responsible ML workflow in which model performance is evaluated alongside explainability, fairness, drift monitoring, and governance.

The current analysis shows:

- 90% overall accuracy
- A measurable but not necessarily discriminatory subgroup performance gap
- Petal length and petal width as the strongest contributors to Virginica predictions
- Significant simulated drift in petal length and petal width
