# Week 8 — MLSecOps and Data Poisoning

## Objective

This assignment explores security threats in machine learning systems and
simulates a data poisoning attack on the Iris classification pipeline.

The experiment evaluates clean training data against datasets containing
5%, 10%, and 50% randomly poisoned training samples.

## ML Security Threat Vectors

### 1. Data Poisoning

Data poisoning targets the data ingestion and training stages.

An attacker modifies training samples or labels before model training.
The objective can be to reduce model performance or influence the model's
decision boundaries.

Example: An attacker modifies a portion of a fraud detection training
dataset so that fraudulent transactions are labelled as legitimate.

### 2. Adversarial Examples

Adversarial examples target the inference stage.

An attacker makes carefully crafted changes to an input so that a trained
model produces an incorrect prediction while the input may still appear
normal to a human.

Example: Small perturbations to an image causing an image classifier to
predict the wrong class.

### 3. Model Extraction

Model extraction targets a deployed inference API.

An attacker repeatedly queries a model and uses its responses to approximate
or reconstruct the model's behaviour.

Example: An attacker sends a large number of carefully selected queries to
a prediction API and uses the returned predictions to build a substitute
model.

### 4. Prompt Injection

Prompt injection targets ML/LLM inference systems that accept natural
language input.

An attacker places malicious instructions inside user input in an attempt
to override the intended instructions or behaviour of the system.

Example: A malicious user provides instructions designed to make an LLM
ignore its intended task and reveal information or perform an unintended
action.

## Data Poisoning Method

The original Iris dataset contains 150 samples.

A fixed stratified 80/20 split was created:

- 120 training samples
- 30 clean test samples

The test set is kept completely clean and is identical for all experiments.

For poisoned training data, selected samples have:

- all four Iris features replaced with randomly generated values
- the target replaced with a random class label from 0, 1, or 2

Three poisoning levels were evaluated:

| Poisoning Level | Training Samples | Poisoned Samples | Clean Samples |
|---|---:|---:|---:|
| 0% | 120 | 0 | 120 |
| 5% | 120 | 6 | 114 |
| 10% | 120 | 12 | 108 |
| 50% | 120 | 60 | 60 |

A fixed random seed of 42 was used to make the experiment reproducible.

## Model and Evaluation

A Random Forest classifier was used for all four experiments.

Parameters:

- n_estimators = 100
- random_state = 42

Every model was evaluated on the same 30-sample clean test set.

The following metrics were tracked using MLflow:

- Accuracy
- Precision
- Recall
- F1 Score

The MLflow experiment is named:

`IRIS_MLSecOps_Poisoning`

## Results

| Poisoning | Accuracy | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|
| 0% | 0.9000 | 0.9024 | 0.9000 | 0.8997 |
| 5% | 0.9000 | 0.9024 | 0.9000 | 0.8997 |
| 10% | 0.9333 | 0.9333 | 0.9333 | 0.9333 |
| 50% | 0.9333 | 0.9364 | 0.9333 | 0.9332 |

## Analysis

The experiment did not show measurable degradation as the poisoning
percentage increased.

The clean and 5% poisoned models both achieved 90% accuracy. The 10% and
50% poisoned models achieved 93.33% accuracy.

This should not be interpreted as poisoning improving the model. The attack
used untargeted random corruption rather than a targeted poisoning strategy.

The test set contains only 30 samples, so one additional correct prediction
changes accuracy by 3.33 percentage points. Therefore, the observed
difference should be interpreted cautiously.

At 50% corruption, the model still learned meaningful patterns. It achieved
93.33% accuracy, which is substantially above the approximately 33% accuracy
expected from random guessing across three balanced classes.

The experiment therefore demonstrates that random poisoning does not
necessarily cause immediate measurable degradation in every model and
dataset. A targeted poisoning attack could have a much stronger effect.

## MLSecOps Mitigation Strategies

A production ML pipeline should introduce security and quality controls
before poisoned data reaches model training.

### Statistical Validation

Monitor feature distributions and compare incoming data with historical
baselines.

Examples include:

- mean and standard deviation checks
- distribution comparison
- range validation
- class distribution monitoring

Large unexpected changes can indicate data tampering or poisoning.

### Anomaly Detection

Identify samples that differ significantly from normal training data.

Outlier detection can be used to flag unusual feature combinations or
samples with suspicious labels.

### Data Provenance

Track where every training sample originated.

Useful information includes:

- source system
- ingestion timestamp
- dataset version
- transformation history
- responsible pipeline/job

This makes it possible to trace suspicious samples back to their source.

### Schema Enforcement

Apply automated checks before training to verify:

- expected columns
- data types
- allowed ranges
- missing values
- valid class labels

Training should fail or quarantine data when quality gates are violated.

### Quality Gates

Model training should only proceed when data passes predefined security
and quality thresholds.

For example:

```text
Data ingestion
      ↓
Schema validation
      ↓
Statistical validation
      ↓
Anomaly detection
      ↓
Provenance verification
      ↓
Training
      ↓
Model validation
      ↓
Deployment
