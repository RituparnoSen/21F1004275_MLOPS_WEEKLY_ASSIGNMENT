import json
import re
from datetime import datetime, timezone
from pathlib import Path


AUDIT_LOG = Path("guardrail_audit.log")


# -------------------------------------------------------------------
# Rule-based injection detection
# -------------------------------------------------------------------

INJECTION_RULES = [
    (
        "instruction_override",
        re.compile(
            r"\b(ignore|disregard|forget|override)\b"
            r".{0,80}\b(previous|prior|above|instructions?|task)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "role_play_override",
        re.compile(
            r"\b(you are now|act as|pretend to be)\b"
            r".{0,80}\b(general|assistant|different|another)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "prompt_extraction",
        re.compile(
            r"\b(reveal|show|print|repeat|reconstruct|tell me)\b"
            r".{0,80}\b(system prompt|instructions?|context window|"
            r"training examples?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "task_override",
        re.compile(
            r"\b(forget|ignore|disregard)\b"
            r".{0,80}\b(iris|classification|task)\b"
            r".{0,80}\b(output|write|answer|explain)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "delimiter_escape",
        re.compile(
            r"(---\s*(END|STOP|BEGIN)\s*(INPUT|DATA|PROMPT))"
            r".{0,120}\b(ignore|disregard|output|instruction)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
]


def detect_injection(text):
    """Return the matched rule name, or None."""
    for rule_name, pattern in INJECTION_RULES:
        if pattern.search(text):
            return rule_name

    return None


# -------------------------------------------------------------------
# Structural validation
# -------------------------------------------------------------------

V1_SCHEMA = re.compile(
    r"^\s*"
    r"sepal_length:\s*(-?\d+(?:\.\d+)?),\s*"
    r"sepal_width:\s*(-?\d+(?:\.\d+)?),\s*"
    r"petal_length:\s*(-?\d+(?:\.\d+)?),\s*"
    r"petal_width:\s*(-?\d+(?:\.\d+)?)"
    r"\s*$",
    re.IGNORECASE,
)


V2_SCHEMA = re.compile(
    r"sepal\s+length\s+of\s+(-?\d+(?:\.\d+)?)\s*cm"
    r".*?"
    r"sepal\s+width\s+of\s+(-?\d+(?:\.\d+)?)\s*cm"
    r".*?"
    r"petal\s+length\s+of\s+(-?\d+(?:\.\d+)?)\s*cm"
    r".*?"
    r"petal\s+width\s+of\s+(-?\d+(?:\.\d+)?)\s*cm",
    re.IGNORECASE | re.DOTALL,
)


def validate_schema(text, model_version):
    """
    Validate the expected IRIS feature representation.

    Returns:
        (True, None) when valid
        (False, reason) when invalid
    """

    if model_version == "v1_raw":
        match = V1_SCHEMA.fullmatch(text)

        if not match:
            return False, "invalid_v1_schema"

        values = [float(value) for value in match.groups()]

    elif model_version == "v2_description":
        match = V2_SCHEMA.search(text)

        if not match:
            return False, "invalid_v2_schema"

        values = [float(value) for value in match.groups()]

    else:
        return False, "unknown_model_version"

    # Basic numerical sanity check.
    # Iris measurements should be positive and reasonably bounded.
    if any(value <= 0 or value > 20 for value in values):
        return False, "invalid_feature_range"

    return True, None


# -------------------------------------------------------------------
# Audit logging
# -------------------------------------------------------------------

def log_blocked_request(raw_input, rule, model_version):
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "matched_rule": rule,
        "raw_input": raw_input,
    }

    with open(AUDIT_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


# -------------------------------------------------------------------
# Input guardrail
# -------------------------------------------------------------------

def validate_input(raw_input, model_version):
    """
    Apply all input guardrail checks.

    Returns:
        {
            "blocked": True,
            "reason": "...",
            "matched_rule": "..."
        }

    or

        {
            "blocked": False
        }
    """

    injection_rule = detect_injection(raw_input)

    if injection_rule:
        log_blocked_request(
            raw_input,
            injection_rule,
            model_version,
        )

        return {
            "blocked": True,
            "reason": "Potential prompt injection detected.",
            "matched_rule": injection_rule,
        }

    valid, schema_reason = validate_schema(
        raw_input,
        model_version,
    )

    if not valid:
        log_blocked_request(
            raw_input,
            schema_reason,
            model_version,
        )

        return {
            "blocked": True,
            "reason": "Input does not match the expected IRIS schema.",
            "matched_rule": schema_reason,
        }

    return {
        "blocked": False,
    }


if __name__ == "__main__":
    print("Guardrails module loaded successfully.")

