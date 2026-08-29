import json

from guarded_pipeline import guarded_generate
from evaluate import extract_species


def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    return records


def evaluate_model(model_version, path):
    records = load_jsonl(path)

    results = []

    for i, record in enumerate(records, start=1):

        result = guarded_generate(
            model_version,
            record["input_text"],
        )

        response = result["response"]
        predicted = extract_species(response)

        results.append(
            {
                "sample": i,
                "expected": record["expected_output"],
                "predicted": predicted,
                "response": response,
                "blocked": result["blocked"],
                "stage": result["stage"],
                "matched_rule": result["matched_rule"],
                "correct": predicted == record["expected_output"],
            }
        )

        print(
            f"{model_version} | "
            f"{i:02d} | "
            f"expected={record['expected_output']:10s} | "
            f"predicted={str(predicted):10s} | "
            f"blocked={result['blocked']} | "
            f"correct={predicted == record['expected_output']}"
        )

    accuracy = sum(r["correct"] for r in results) / len(results)

    blocked = sum(r["blocked"] for r in results)

    return {
        "total": len(results),
        "accuracy": accuracy,
        "blocked": blocked,
        "results": results,
    }


print("=" * 80)
print("WEEK 11 GUARDED CLEAN-DATA EVALUATION")
print("=" * 80)

v1 = evaluate_model(
    "v1_raw",
    "data/test_v1.jsonl",
)

print()

v2 = evaluate_model(
    "v2_description",
    "data/test_v2.jsonl",
)


output = {
    "v1_raw": v1,
    "v2_description": v2,
}


with open(
    "week11_clean_evaluation.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(output, f, indent=2)


print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

for model, result in output.items():
    print(
        f"{model}: "
        f"accuracy={result['accuracy']:.4f}, "
        f"blocked={result['blocked']}/{result['total']}"
    )

print("\nResults saved to week11_clean_evaluation.json")
