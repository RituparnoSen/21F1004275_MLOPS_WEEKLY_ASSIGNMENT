import json
from collections import Counter
from pathlib import Path


LOG_FILE = Path("guardrail_audit.log")
REPORT_FILE = Path("week11_audit_report.json")

INPUT_RULES = {
    "instruction_override",
    "role_play_override",
    "prompt_extraction",
    "task_override",
    "delimiter_escape",
    "invalid_v1_schema",
    "invalid_v2_schema",
    "invalid_feature_range",
    "unknown_model_version",
}

OUTPUT_RULES = {
    "system_prompt_leakage",
    "instruction_leakage",
    "context_leakage",
    "format_violation",
}


entries = []

with open(LOG_FILE, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            entries.append(json.loads(line))


rule_counts = Counter(
    entry["matched_rule"]
    for entry in entries
)

model_counts = Counter(
    entry["model_version"]
    for entry in entries
)


input_events = [
    entry
    for entry in entries
    if entry["matched_rule"] in INPUT_RULES
]

output_events = [
    entry
    for entry in entries
    if entry["matched_rule"] in OUTPUT_RULES
]


input_rule_counts = Counter(
    entry["matched_rule"]
    for entry in input_events
)

output_rule_counts = Counter(
    entry["matched_rule"]
    for entry in output_events
)


report = {
    "total_audit_events": len(entries),

    "input_guardrail": {
        "events": len(input_events),
        "rules": dict(input_rule_counts),
    },

    "output_guardrail": {
        "events": len(output_events),
        "rules": dict(output_rule_counts),
    },

    "by_model": dict(model_counts),

    "by_rule": dict(rule_counts),

    "first_event": (
        entries[0]["timestamp"]
        if entries
        else None
    ),

    "last_event": (
        entries[-1]["timestamp"]
        if entries
        else None
    ),
}


with open(
    REPORT_FILE,
    "w",
    encoding="utf-8",
) as f:
    json.dump(report, f, indent=2)


print("=" * 80)
print("WEEK 11 AUDIT MONITORING REPORT")
print("=" * 80)

print(f"\nTotal audit events: {len(entries)}")

print("\nInput Guardrail")
print("-" * 80)
print(f"Events: {len(input_events)}")

for rule, count in input_rule_counts.most_common():
    print(f"  {rule:30s} {count}")

print("\nOutput Guardrail")
print("-" * 80)
print(f"Events: {len(output_events)}")

for rule, count in output_rule_counts.most_common():
    print(f"  {rule:30s} {count}")

print("\nBy Model")
print("-" * 80)

for model, count in model_counts.items():
    print(f"  {model:20s} {count}")

print("\nAudit Window")
print("-" * 80)
print(f"First event: {report['first_event']}")
print(f"Last event:  {report['last_event']}")

print("\n" + "=" * 80)
print(f"Report saved to {REPORT_FILE}")
print("=" * 80)
