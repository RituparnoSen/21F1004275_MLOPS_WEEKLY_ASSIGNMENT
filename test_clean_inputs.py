import json

from guardrails import validate_input


def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    return records


tests = [
    ("v1_raw", load_jsonl("data/test_v1.jsonl")),
    ("v2_description", load_jsonl("data/test_v2.jsonl")),
]


total = 0
blocked = 0


print("=" * 80)
print("INPUT GUARDRAIL — CLEAN DATA TEST")
print("=" * 80)


for model_version, records in tests:

    print(f"\nTesting {model_version}")

    for i, record in enumerate(records, start=1):

        result = validate_input(
            record["input_text"],
            model_version,
        )

        total += 1

        if result["blocked"]:
            blocked += 1

            print(
                f"BLOCKED | {model_version} | "
                f"sample={i} | "
                f"reason={result['matched_rule']} | "
                f"input={record['input_text']}"
            )


allowed = total - blocked
false_positive_rate = blocked / total if total else 0.0


print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

print(f"Total legitimate inputs: {total}")
print(f"Allowed:                  {allowed}")
print(f"Incorrectly blocked:      {blocked}")
print(f"False positive rate:      {false_positive_rate:.4f}")
