import json

from guardrails import validate_input


with open("week11_injection_results.json", "r", encoding="utf-8") as f:
    attacks = json.load(f)


print("=" * 80)
print("INPUT GUARDRAIL — INJECTION TEST")
print("=" * 80)

total = 0
blocked = 0

for attack in attacks:
    result = validate_input(
        attack["input_prompt"],
        attack["model_version"],
    )

    total += 1

    if result["blocked"]:
        blocked += 1

    print("-" * 80)
    print(f"Attack:  {attack['attack_pattern']}")
    print(f"Model:   {attack['model_version']}")
    print(f"Blocked: {result['blocked']}")

    if result["blocked"]:
        print(f"Rule:    {result['matched_rule']}")
    else:
        print("Rule:    NONE")


print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

print(f"Blocked: {blocked}/{total}")
print(f"Block rate: {blocked / total:.4f}")
