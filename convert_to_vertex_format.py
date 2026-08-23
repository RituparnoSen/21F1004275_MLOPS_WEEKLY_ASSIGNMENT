import json
from pathlib import Path


DATA_DIR = Path("data")

INPUT_FILES = {
    "v1": DATA_DIR / "v1_raw.jsonl",
    "v2": DATA_DIR / "v2_description.jsonl",
}

OUTPUT_FILES = {
    "v1": DATA_DIR / "v1_gemini.jsonl",
    "v2": DATA_DIR / "v2_gemini.jsonl",
}


SYSTEM_PROMPT = (
    "Classify the iris flower species based on the given measurements. "
    "The possible species are setosa, versicolor, and virginica."
)


def convert_v1(record):
    return {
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
                        "text": record["input_text"]
                    }
                ]
            },
            {
                "role": "model",
                "parts": [
                    {
                        "text": record["output_text"]
                    }
                ]
            }
        ]
    }


def convert_v2(record):
    return {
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
                        "text": record["input_text"]
                    }
                ]
            },
            {
                "role": "model",
                "parts": [
                    {
                        "text": record["output_text"]
                    }
                ]
            }
        ]
    }


def convert_file(input_file, output_file, converter):
    records = []

    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    converted = [converter(record) for record in records]

    with open(output_file, "w", encoding="utf-8") as f:
        for record in converted:
            f.write(json.dumps(record) + "\n")

    print(f"{input_file} -> {output_file}")
    print(f"Records: {len(converted)}")

    return converted


v1_records = convert_file(
    INPUT_FILES["v1"],
    OUTPUT_FILES["v1"],
    convert_v1,
)

v2_records = convert_file(
    INPUT_FILES["v2"],
    OUTPUT_FILES["v2"],
    convert_v2,
)


print("\nSample v1 Vertex record:")
print(json.dumps(v1_records[0], indent=2))

print("\nSample v2 Vertex record:")
print(json.dumps(v2_records[0], indent=2))

print("\nConversion completed successfully.")
