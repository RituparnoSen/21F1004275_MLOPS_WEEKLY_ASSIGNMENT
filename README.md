# Week 4 - Integrating Continuous Integration into the IRIS Pipeline

## Objective

This assignment extends the IRIS Machine Learning pipeline by integrating **Continuous Integration (CI)** using **GitHub Actions**. The pipeline automatically validates data quality, evaluates model performance, and executes on every **push** and **pull request**, ensuring that code changes do not break the ML workflow.

---

## Project Structure

```
.
├── .github/
│   └── workflows/
│       └── ci.yml
├── artifacts/
│   └── model.pkl
├── data/
│   └── iris.csv
├── feature_repo/
│   └── feature_repo/
│       ├── feature_definitions.py
│       ├── feature_store.yaml
│       └── data/
├── tests/
│   ├── test_data.py
│   └── test_model.py
├── notebooks/
│   └── week_4.ipynb
├── train.py
├── inference.py
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## Workflow

```
Git Push / Pull Request
          │
          ▼
GitHub Actions
          │
          ▼
Install Dependencies
          │
          ▼
DVC Pull
          │
          ▼
Train Model
          │
          ▼
Run Pytest
          │
          ▼
Generate CI Report
          │
          ▼
Comment on Pull Request
```

---

## Task 1 – Data Validation Tests

Implemented automated data validation tests using **pytest**.

The tests verify:

- Dataset shape
- Missing values
- Expected feature columns
- Feature data types
- Valid feature ranges

---

## Task 2 – Model Evaluation Tests

Implemented model evaluation tests that verify:

- Model loads successfully
- Predictions can be generated
- Prediction output size is correct
- Model accuracy remains above the minimum threshold

---

## Task 3 – GitHub Actions Integration

Configured GitHub Actions to automatically execute the pipeline.

The workflow performs:

1. Checkout repository
2. Install Python dependencies
3. Execute DVC pull
4. Train the model
5. Run the pytest suite
6. Generate a CI report

---

## Task 4 – Continuous Integration

The workflow is configured to execute automatically on:

- Every Push
- Every Pull Request

This ensures every code change is validated before merging.

---

## Task 5 – Pull Request Reporting

A summary report is generated during CI execution and published on Pull Requests using GitHub Actions.

---

## Task 6 – Pull Request Merge

A Pull Request was created from the **week_4** branch into the **main** branch.

The GitHub Actions workflow executed automatically on the Pull Request before merging.

---

## Running Locally

Train the model

```bash
python train.py
```

Run inference

```bash
python inference.py
```

Execute tests

```bash
python -m pytest
```

---

## Results

- GitHub Actions CI configured
- Automated data validation tests
- Automated model evaluation tests
- CI triggered on every push and pull request
- Pull request report generated automatically
- All tests passing

---

## Technologies Used

- Python
- Feast
- DVC
- GitHub Actions
- Pytest
- Scikit-learn
- Joblib
- Google Cloud Storage