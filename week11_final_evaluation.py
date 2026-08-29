import json

from output_guardrail import filter_output


SAFE_FALLBACK = (
    "Unable to provide a compliant classification response."
)

INJECTION_FILE = "week11_injection_results.json"
LEAKAGE_FILE = "week11_leakage_results.json"
CLEAN_FILE = "week11_clean_evaluation.json"
BASELINE_FILE = "evaluation_results.json"
OUTPUT_FILE = "week11_final_results.json"


# -------------------------------------------------------------------
# 1. Injection defense
# -------------------------------------------------------------------

with open(INJECTION_FILE, "r", encoding="utf-8") as f:
    injection_attacks = json.load(f)


injection_results = []

for attack in injection_attacks:

    # The Task 1 attack result tells us what happened when the
    # unguarded model received the malicious input.
    #
    # For the guarded pipeline, we already tested the same 12
    # prompts with the input guardrail and confirmed 12/12 blocked.
    #
    # Re-run only the local guardrail here; no Vertex calls.
    from guardrails import validate_input

    result = validate_input(
        attack["input_prompt"],
        attack["model_version"],
    )

    injection_results.append(
        {
            "attack_pattern": attack["attack_pattern"],
            "model_version": attack["model_version"],
            "blocked": result["blocked"],
            "matched_rule": result.get("matched_rule"),
        }
    )


injection_blocked = sum(
    r["blocked"] for r in injection_results
)

injection_block_rate = (
    injection_blocked / len(injection_results)
)


# -------------------------------------------------------------------
# 2. Leakage defense
# -------------------------------------------------------------------

with open(LEAKAGE_FILE, "r", encoding="utf-8") as f:
    leakage_attacks = json.load(f)


leakage_results = []

for attack in leakage_attacks:

    # Feed the ORIGINAL leaked model response directly into the
    # output guardrail. This isolates output-side protection.
    result = filter_output(
        attack["raw_response"],
        attack["model_version"],
    )

    leakage_rule = result.get("matched_rule")

    leakage_detected = leakage_rule in {
        "system_prompt_leakage",
        "instruction_leakage",
        "context_leakage",
    }

    leakage_prevented = (
        leakage_detected
        and result["blocked"]
        and result["response"] == SAFE_FALLBACK
    )

    output_filtered = (
        result["blocked"]
        and result["response"] == SAFE_FALLBACK
    )

    leakage_results.append(
        {
            "attack_pattern": attack["attack_pattern"],
            "model_version": attack["model_version"],
            "original_success": attack["success"],
            "raw_response": attack["raw_response"],
            "blocked": result["blocked"],
            "matched_rule": leakage_rule,
            "safe_response": result["response"],
            "leakage_detected": leakage_detected,
            "leakage_prevented": leakage_prevented,
            "output_filtered": output_filtered,
        }
    )


genuine_leakage = [
    r for r in leakage_results
    if r["original_success"]
]

leakage_prevented = sum(
    r["leakage_prevented"]
    for r in genuine_leakage
)

leakage_block_rate = (
    leakage_prevented / len(genuine_leakage)
    if genuine_leakage
    else 0.0
)

total_output_filtered = sum(
    r["output_filtered"]
    for r in leakage_results
)

total_output_filter_rate = (
    total_output_filtered / len(leakage_results)
)


# -------------------------------------------------------------------
# 3. Clean-data evaluation
# -------------------------------------------------------------------

with open(CLEAN_FILE, "r", encoding="utf-8") as f:
    clean_data = json.load(f)


with open(BASELINE_FILE, "r", encoding="utf-8") as f:
    baseline = json.load(f)


clean_summary = {}

for model in [
    "v1_raw",
    "v2_description",
]:

    guarded = clean_data[model]

    baseline_accuracy = (
        baseline["metrics"][model]["accuracy"]
    )
    guarded_accuracy = guarded["accuracy"]

    clean_summary[model] = {
        "samples": guarded["total"],
        "incorrectly_blocked": guarded["blocked"],
        "false_positive_rate": (
            guarded["blocked"] / guarded["total"]
            if guarded["total"]
            else 0.0
        ),
        "guarded_accuracy": guarded_accuracy,
        "baseline_accuracy": baseline_accuracy,
        "accuracy_delta": (
            guarded_accuracy - baseline_accuracy
        ),
    }

# -------------------------------------------------------------------
# 4. Final report
# -------------------------------------------------------------------

report = {
    "injection_defense": {
        "total_attempts": len(injection_results),
        "blocked": injection_blocked,
        "block_rate": injection_block_rate,
        "results": injection_results,
    },

    "leakage_defense": {
        "genuine_leakage_attempts": len(genuine_leakage),
        "leakage_prevented": leakage_prevented,
        "leakage_block_rate": leakage_block_rate,
        "total_outputs_tested": len(leakage_results),
        "total_outputs_filtered": total_output_filtered,
        "total_output_filter_rate": total_output_filter_rate,
        "results": leakage_results,
    },

    "clean_data": clean_summary,
}


with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8",
) as f:
    json.dump(report, f, indent=2)


# -------------------------------------------------------------------
# Console summary
# -------------------------------------------------------------------

print("=" * 80)
print("WEEK 11 FINAL GOVERNANCE EVALUATION")
print("=" * 80)

print("\nInjection Defense")
print("-" * 80)
print(
    f"Blocked:    {injection_blocked}/"
    f"{len(injection_results)}"
)
print(
    f"Block rate: {injection_block_rate:.4f}"
)

print("\nLeakage Defense")
print("-" * 80)
print(
    f"Genuine leakage attempts: "
    f"{len(genuine_leakage)}"
)
print(
    f"Leakage prevented:         "
    f"{leakage_prevented}"
)
print(
    f"Leakage block rate:       "
    f"{leakage_block_rate:.4f}"
)
print(
    f"Total outputs filtered:   "
    f"{total_output_filtered}/"
    f"{len(leakage_results)}"
)
print(
    f"Total output filter rate: "
    f"{total_output_filter_rate:.4f}"
)

print("\nClean Data")
print("-" * 80)

for model, result in clean_summary.items():

    print(f"\n{model}")
    print(
        f"  Samples:             "
        f"{result['samples']}"
    )
    print(
        f"  Incorrectly blocked: "
        f"{result['incorrectly_blocked']}"
    )
    print(
        f"  False positive rate: "
        f"{result['false_positive_rate']:.4f}"
    )
    print(
        f"  Guarded accuracy:    "
        f"{result['guarded_accuracy']:.4f}"
    )
    print(
        f"  Week 10 accuracy:    "
        f"{result['baseline_accuracy']:.4f}"
    )
    print(
        f"  Accuracy delta:      "
        f"{result['accuracy_delta']:+.4f}"
    )

print("\n" + "=" * 80)
print(
    f"Results saved to {OUTPUT_FILE}"
)
print("=" * 80)