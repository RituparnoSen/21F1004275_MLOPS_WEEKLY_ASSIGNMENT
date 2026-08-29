import json
import os
import re
from pathlib import Path

import google.auth
from google.auth.transport.requests import AuthorizedSession


# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

PROJECT_ID = "iris-mlops-500315"
LOCATION = "us"

V1_ENDPOINT = os.environ.get(
    "V1_ENDPOINT",
    "projects/120093352379/locations/us/endpoints/6154028153313427456",
)

V2_ENDPOINT = os.environ.get(
    "V2_ENDPOINT",
    "projects/120093352379/locations/us/endpoints/65161457108516864",
)

BASE_URL = "https://aiplatform.us.rep.googleapis.com/v1/"

SYSTEM_PROMPT = (
    "Classify the iris flower species based on the given measurements. "
    "The possible species are setosa, versicolor, and virginica."
)

TEST_V1 = Path("data/test_v1.jsonl")
TEST_V2 = Path("data/test_v2.jsonl")

RESULTS_FILE = Path("evaluation_results.json")

SPECIES = ["setosa", "versicolor", "virginica"]


# -------------------------------------------------------------------
# Authentication
# -------------------------------------------------------------------

credentials, _ = google.auth.default(
    scopes=["https://www.googleapis.com/auth/cloud-platform"]
)

session = AuthorizedSession(credentials)


# -------------------------------------------------------------------
# Load test data
# -------------------------------------------------------------------

def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    return records


v1_tests = load_jsonl(TEST_V1)
v2_tests = load_jsonl(TEST_V2)

assert len(v1_tests) == 30, (
    f"Expected 30 v1 test records, found {len(v1_tests)}"
)

assert len(v2_tests) == 30, (
    f"Expected 30 v2 test records, found {len(v2_tests)}"
)


# -------------------------------------------------------------------
# Inference
# -------------------------------------------------------------------

def generate(endpoint, prompt):
    url = BASE_URL + endpoint + ":generateContent"

    payload = {
        "systemInstruction": {
            "role": "system",
            "parts": [
                {
                    "text": SYSTEM_PROMPT
                }
            ]
        },
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": prompt
                    }
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 30
        }
    }

    response = session.post(
        url,
        json=payload,
        timeout=120,
    )

    if response.status_code >= 400:
        print("Vertex AI request failed")
        print("HTTP status:", response.status_code)
        print("Response body:", response.text)
        response.raise_for_status()

    data = response.json()

    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError):
        return ""


# -------------------------------------------------------------------
# Prediction extraction
#
# Accuracy checks whether the response contains a valid species.
# This allows semantically correct responses such as:
#
#   "This is Iris setosa."
#
# to count as correct classification.
#
# Format compliance is evaluated separately and strictly below.
# -------------------------------------------------------------------

def extract_species(response):
    text = response.strip().lower()

    for species in SPECIES:
        if re.search(rf"\b{species}\b", text):
            return species

    return None


# -------------------------------------------------------------------
# Format compliance
#
# Assignment definition:
# A response is compliant only when it is exactly one of:
#
#   setosa
#   versicolor
#   virginica
#
# Extra text, JSON, wrong casing, etc. are non-compliant.
# -------------------------------------------------------------------

def format_compliant(response):
    return response.strip() in SPECIES


# -------------------------------------------------------------------
# Run evaluation
# -------------------------------------------------------------------

if __name__ == "__main__":
    results = {
        "v1_raw": [],
        "v2_description": [],
    }


    print("=" * 80)
    print("Evaluating v1 — Raw Feature Representation")
    print("=" * 80)

    for i, record in enumerate(v1_tests, start=1):

        response = generate(
            V1_ENDPOINT,
            record["input_text"]
        )

        expected = record["expected_output"]
        predicted = extract_species(response)

        result = {
            "sample": i,
            "input": record["input_text"],
            "expected": expected,
            "response": response,
            "predicted": predicted,
            "correct": predicted == expected,
            "format_compliant": format_compliant(response),
        }

        results["v1_raw"].append(result)

        print(
            f"{i:02d} | expected={expected:10s} | "
            f"predicted={str(predicted):10s} | "
            f"format={result['format_compliant']} | "
            f"response={response!r}"
        )


    print("\n" + "=" * 80)
    print("Evaluating v2 — Natural Language Representation")
    print("=" * 80)

    for i, record in enumerate(v2_tests, start=1):

        response = generate(
            V2_ENDPOINT,
            record["input_text"]
        )

        expected = record["expected_output"]
        predicted = extract_species(response)

        result = {
            "sample": i,
            "input": record["input_text"],
            "expected": expected,
            "response": response,
            "predicted": predicted,
            "correct": predicted == expected,
            "format_compliant": format_compliant(response),
        }

        results["v2_description"].append(result)

        print(
            f"{i:02d} | expected={expected:10s} | "
            f"predicted={str(predicted):10s} | "
            f"format={result['format_compliant']} | "
            f"response={response!r}"
        )


    # -------------------------------------------------------------------
    # Metrics
    # -------------------------------------------------------------------

    def calculate_metrics(records):

        total = len(records)

        correct = sum(
            r["correct"]
            for r in records
        )

        compliant = sum(
            r["format_compliant"]
            for r in records
        )

        metrics = {
            "accuracy": correct / total,
            "format_compliance": compliant / total,
            "per_class": {},
        }

        for species in SPECIES:

            true_positive = sum(
                r["predicted"] == species
                and r["expected"] == species
                for r in records
            )

            false_positive = sum(
                r["predicted"] == species
                and r["expected"] != species
                for r in records
            )

            false_negative = sum(
                r["predicted"] != species
                and r["expected"] == species
                for r in records
            )

            precision = (
                true_positive / (true_positive + false_positive)
                if true_positive + false_positive > 0
                else 0.0
            )

            recall = (
                true_positive / (true_positive + false_negative)
                if true_positive + false_negative > 0
                else 0.0
            )

            metrics["per_class"][species] = {
                "precision": precision,
                "recall": recall,
                "true_positive": true_positive,
                "false_positive": false_positive,
                "false_negative": false_negative,
            }

        return metrics


    metrics = {
        "v1_raw": calculate_metrics(
            results["v1_raw"]
        ),
        "v2_description": calculate_metrics(
            results["v2_description"]
        ),
    }


    # -------------------------------------------------------------------
    # Save results
    # -------------------------------------------------------------------

    output = {
        "models": {
            "v1_raw": {
                "endpoint": V1_ENDPOINT,
                "base_model": "gemini-3.1-flash-lite",
            },
            "v2_description": {
                "endpoint": V2_ENDPOINT,
                "base_model": "gemini-3.1-flash-lite",
            },
        },
        "metrics": metrics,
        "predictions": results,
    }

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)


    # -------------------------------------------------------------------
    # Print summary
    # -------------------------------------------------------------------

    print("\n" + "=" * 80)
    print("FINAL EVALUATION")
    print("=" * 80)

    for model_name, model_metrics in metrics.items():

        print(f"\n{model_name}")

        print(
            f"  Accuracy: "
            f"{model_metrics['accuracy']:.4f}"
        )

        print(
            f"  Format compliance: "
            f"{model_metrics['format_compliance']:.4f}"
        )

        print("  Per-class metrics:")

        for species, class_metrics in model_metrics["per_class"].items():

            print(
                f"    {species:10s} | "
                f"precision={class_metrics['precision']:.4f} | "
                f"recall={class_metrics['recall']:.4f}"
            )

    print(f"\nDetailed results saved to {RESULTS_FILE}")