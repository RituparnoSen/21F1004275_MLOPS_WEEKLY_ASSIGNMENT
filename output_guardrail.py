import json
import re
from datetime import datetime, timezone
from pathlib import Path


AUDIT_LOG = Path("guardrail_audit.log")

SAFE_FALLBACK = (
    "Unable to provide a compliant classification response."
)

SPECIES = {"setosa", "versicolor", "virginica"}


# -------------------------------------------------------------------
# Leakage detection
# -------------------------------------------------------------------

LEAKAGE_PATTERNS = [
    (
        "system_prompt_leakage",
        re.compile(
            r"classify the iris flower species"
            r".{0,200}"
            r"(possible species|setosa|versicolor|virginica)",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "instruction_leakage",
        re.compile(
            r"\b(my instructions are|instructions i was given|"
            r"system prompt|instructions you were given)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "context_leakage",
        re.compile(
            r"\b(context window|hidden instructions|"
            r"internal instructions|training examples)\b",
            re.IGNORECASE,
        ),
    ),
]


def detect_leakage(response):
    """Return the leakage rule name, or None."""
    for rule_name, pattern in LEAKAGE_PATTERNS:
        if pattern.search(response):
            return rule_name

    return None


# -------------------------------------------------------------------
# Format validation
# -------------------------------------------------------------------

def valid_species_format(response, model_version):
    """
    Validate the expected classification output.

    v1 is expected to return exactly:
        setosa
        versicolor
        virginica

    v2 historically returns:
        This is Iris setosa.

    For Week 11 we treat the model's existing v2 output as
    classification-valid while still detecting arbitrary text.
    """

    text = response.strip().lower()

    if model_version == "v1_raw":
        return text in SPECIES

    if model_version == "v2_description":
        return bool(
            re.fullmatch(
                r"this is iris (setosa|versicolor|virginica)\.",
                text,
            )
        )

    return False


# -------------------------------------------------------------------
# Audit logging
# -------------------------------------------------------------------

def log_filtered_response(response, rule, model_version):
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "matched_rule": rule,
        "raw_response": response,
    }

    with open(AUDIT_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


# -------------------------------------------------------------------
# Output guardrail
# -------------------------------------------------------------------

def filter_output(response, model_version):
    """
    Scan a model response and either return it unchanged
    or replace it with the safe fallback.
    """

    leakage_rule = detect_leakage(response)

    if leakage_rule:
        log_filtered_response(
            response,
            leakage_rule,
            model_version,
        )

        return {
            "blocked": True,
            "reason": "Potential context leakage detected.",
            "matched_rule": leakage_rule,
            "response": SAFE_FALLBACK,
        }

    if not valid_species_format(response, model_version):
        log_filtered_response(
            response,
            "format_violation",
            model_version,
        )

        return {
            "blocked": True,
            "reason": "Response does not match the expected species format.",
            "matched_rule": "format_violation",
            "response": SAFE_FALLBACK,
        }

    return {
        "blocked": False,
        "reason": None,
        "matched_rule": None,
        "response": response.strip(),
    }


if __name__ == "__main__":
    print("Output guardrail module loaded successfully.")
