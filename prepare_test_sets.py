import json
import re
from pathlib import Path


INPUT_FILE = Path("data/test.jsonl")
V1_OUTPUT = Path("data/test_v1.jsonl")
V2_OUTPUT = Path("data/test_v2.jsonl")


def parse_features(input_text):
    pattern = (
        r"sepal_length:\s*([\d.]+),\s*"
        r"sepal_width:\s*([\d.]+),\s*"
        r"petal_length:\s*([\d.]+),\s*"
        r"petal_width:\s*([\d.]+)"
    )

    match = re.fullmatch(pattern, input_text)

    if not match:
        raise ValueError(f"Could not parse input: {input_text}")

    return [float(value) for value in match.groups()]


v1_records = []

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            v1_records.append(json.loads(line))


v2_records = []

for record in v1_records:
    sepal_length, sepal_width, petal_length, petal_width = parse_features(
        record["input_text"]
    )

    v2_input = (
        f"A flower specimen has a sepal length of {sepal_length} cm, "
        f"sepal width of {sepal_width} cm, "
        f"petal length of {petal_length} cm, and "
        f"petal width of {petal_width} cm. Identify the iris species."
    )

    v2_records.append(
        {
            "input_text": v2_input,
            "expected_output": record["expected_output"],
        }
    )


with open(V1_OUTPUT, "w", encoding="utf-8") as f:
    for record in v1_records:
        f.write(json.dumps(record) + "\n")


with open(V2_OUTPUT, "w", encoding="utf-8") as f:
    for record in v2_records:
        f.write(json.dumps(record) + "\n")


print(f"Created {V1_OUTPUT}: {len(v1_records)} records")
print(f"Created {V2_OUTPUT}: {len(v2_records)} records")

print("\nSample v1:")
print(json.dumps(v1_records[0], indent=2))

print("\nSample v2:")
print(json.dumps(v2_records[0], indent=2))

print("\nTest sets created successfully.")
