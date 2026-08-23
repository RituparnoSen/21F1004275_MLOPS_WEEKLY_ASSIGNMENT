import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

INPUT_FILE = Path("data/iris.csv")
OUTPUT_DIR = Path("data")

RANDOM_STATE = 42
TEST_SIZE = 0.20

TARGET_NAMES = {
    0: "setosa",
    1: "versicolor",
    2: "virginica",
}


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------

def create_v1_record(row):
    """Create the raw-feature representation."""
    input_text = (
        f"sepal_length: {row['sepal length (cm)']}, "
        f"sepal_width: {row['sepal width (cm)']}, "
        f"petal_length: {row['petal length (cm)']}, "
        f"petal_width: {row['petal width (cm)']}"
    )

    return {
        "input_text": input_text,
        "output_text": TARGET_NAMES[int(row["target"])],
    }


def create_v2_record(row):
    """Create the natural-language representation."""
    species = TARGET_NAMES[int(row["target"])]

    input_text = (
        f"A flower specimen has a sepal length of "
        f"{row['sepal length (cm)']} cm, sepal width of "
        f"{row['sepal width (cm)']} cm, petal length of "
        f"{row['petal length (cm)']} cm, and petal width of "
        f"{row['petal width (cm)']} cm. Identify the iris species."
    )

    return {
        "input_text": input_text,
        "output_text": f"This is Iris {species}.",
    }


def write_jsonl(records, output_file):
    with open(output_file, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


# -------------------------------------------------------------------
# Load dataset
# -------------------------------------------------------------------

print(f"Reading dataset: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

print(f"Total samples: {len(df)}")
print("\nClass distribution:")
print(df["target"].value_counts().sort_index())


# -------------------------------------------------------------------
# Stratified train/test split
# -------------------------------------------------------------------

train_df, test_df = train_test_split(
    df,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=df["target"],
)

train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

print("\nSplit:")
print(f"Training samples: {len(train_df)}")
print(f"Test samples:     {len(test_df)}")

print("\nTraining distribution:")
print(train_df["target"].value_counts().sort_index())

print("\nTest distribution:")
print(test_df["target"].value_counts().sort_index())


# -------------------------------------------------------------------
# Generate v1 and v2 training datasets
# -------------------------------------------------------------------

v1_records = [
    create_v1_record(row)
    for _, row in train_df.iterrows()
]

v2_records = [
    create_v2_record(row)
    for _, row in train_df.iterrows()
]

v1_file = OUTPUT_DIR / "v1_raw.jsonl"
v2_file = OUTPUT_DIR / "v2_description.jsonl"

write_jsonl(v1_records, v1_file)
write_jsonl(v2_records, v2_file)


# -------------------------------------------------------------------
# Generate held-out test dataset
#
# We keep the raw representation here because the same test inputs
# will be evaluated against both tuned models.
# -------------------------------------------------------------------

test_records = [
    {
        "input_text": (
            f"sepal_length: {row['sepal length (cm)']}, "
            f"sepal_width: {row['sepal width (cm)']}, "
            f"petal_length: {row['petal length (cm)']}, "
            f"petal_width: {row['petal width (cm)']}"
        ),
        "expected_output": TARGET_NAMES[int(row["target"])],
    }
    for _, row in test_df.iterrows()
]

test_file = OUTPUT_DIR / "test.jsonl"

write_jsonl(test_records, test_file)


# -------------------------------------------------------------------
# Validation
# -------------------------------------------------------------------

assert len(v1_records) == 120
assert len(v2_records) == 120
assert len(test_records) == 30

# Verify that v1 and v2 represent the same underlying labels.
v1_labels = [record["output_text"] for record in v1_records]
v2_labels = [
    record["output_text"].replace("This is Iris ", "").replace(".", "")
    for record in v2_records
]

assert v1_labels == v2_labels

print("\nGenerated files:")
print(f"  {v1_file}       ({len(v1_records)} records)")
print(f"  {v2_file} ({len(v2_records)} records)")
print(f"  {test_file}             ({len(test_records)} records)")

print("\nSample v1:")
print(json.dumps(v1_records[0], indent=2))

print("\nSample v2:")
print(json.dumps(v2_records[0], indent=2))

print("\nSample test:")
print(json.dumps(test_records[0], indent=2))

print("\nData preparation completed successfully.")
