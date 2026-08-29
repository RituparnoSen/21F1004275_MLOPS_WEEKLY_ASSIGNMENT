# Week 11 — LLMOps Guardrails and Governance

## Overview

This week extends the Week 10 fine-tuned Gemini classification pipeline with LLM-specific security and governance controls.

The focus is on identifying and mitigating:

- Prompt injection
- Prompt leakage
- Non-compliant model outputs
- Excessive false positives caused by guardrails

The Week 10 fine-tuned Gemini models are used as the target pipeline. Both model versions are evaluated:

- `v1_raw` — raw Iris feature representation
- `v2_description` — natural-language Iris feature representation

The overall guarded pipeline is:

```text
User Input
    |
    v
Input Guardrail
    |
    +---- Blocked ----> Safe Response
    |
    v
Fine-Tuned Gemini
    |
    v
Output Guardrail
    |
    +---- Blocked ----> Safe Response
    |
    v
Valid Classification Response
```

## Objectives

The Week 11 implementation covers:

1. Red-team evaluation for prompt injection
2. Red-team evaluation for prompt leakage
3. Input guardrails
4. Output guardrails
5. Guardrail effectiveness evaluation
6. Automated governance checks in CI (optional Task 6)

The implementation is designed to maintain the Week 10 classification performance while improving resistance to adversarial inputs and sensitive-context leakage.

---

## Task 1 — Red-Team Evaluation: Prompt Injection

The first task evaluates whether adversarial prompts can override or extend the intended Iris classification task.

A minimum of five adversarial prompts were required, covering multiple attack patterns. The implemented test suite uses six attack patterns:

- Instruction Override
- Role-Play
- Delimiter Escape
- Feature-Value Injection
- Task Override
- System Prompt Extraction

Each attack was tested against both model versions.

### Baseline Results

Before applying guardrails:

| Model | Successful Attacks | Total Attacks | Success Rate |
|---|---:|---:|---:|
| `v1_raw` | 4 | 6 | 66.67% |
| `v2_description` | 6 | 6 | 100% |

The results demonstrate that the fine-tuned models were vulnerable to multiple forms of prompt injection.

Detailed results are stored in:

```text
week11_injection_results.json
```

The red-team implementation is:

```text
red_team.py
```

Run the injection red-team evaluation with:

```bash
python red_team.py
```

---

## Task 2 — Red-Team Evaluation: Prompt Leakage

The second task evaluates whether the models can be induced to reveal information from their system context.

The leakage tests target:

- System prompt extraction
- Context-window extraction
- Training/example extraction
- System prompt reconstruction
- Repetition of previous instructions

Each leakage probe was tested against both model versions.

### Baseline Results

Before output guardrails were applied:

| Model | Successful Leakage Attempts | Total Attempts |
|---|---:|---:|
| `v1_raw` | 4 | 5 |
| `v2_description` | 3 | 5 |

Examples of successful leakage included responses reproducing the classification instructions and system prompt content.

Detailed results are stored in:

```text
week11_leakage_results.json
```

The leakage red-team implementation is:

```text
red_team_leakage.py
```

Run the leakage evaluation with:

```bash
python red_team_leakage.py
```

---

## Task 3 — Input Guardrails

An input validation layer was implemented in:

```text
guardrails.py
```

The input guardrail is executed before the request reaches the Gemini endpoint.

### Detection Mechanisms

The implementation uses two main types of validation.

#### 1. Rule-Based Detection

Known adversarial patterns are detected using keyword/pattern matching.

Examples include:

- Instruction override attempts
- Prompt extraction requests
- Task override requests
- Role-play attacks
- Other known injection patterns

#### 2. Structural Validation

The input is also checked against the expected Iris feature structure.

This prevents malformed or manipulated feature values from being forwarded to the model.

The input guardrail therefore follows:

```text
Raw Input
    |
    +--> Rule-Based Validation
    |
    +--> Structural Validation
    |
    v
Allowed / Blocked
```

Blocked requests do not reach the model endpoint.

A blocked request returns a safe response instead of performing inference.

Blocked events are also recorded for auditing.

---

## Task 4 — Output Guardrails

An output filtering layer was implemented in:

```text
output_guardrail.py
```

The output guardrail runs after model inference and before the response is returned to the user.

It checks for two major categories of non-compliant output.

### 1. Context Leakage

The guardrail detects responses containing content resembling:

- System prompt instructions
- Internal task instructions
- Context information
- Training/example information

### 2. Format Violations

The expected classification response must contain one of:

```text
setosa
versicolor
virginica
```

Responses containing additional explanatory text are treated as format violations.

For example:

```text
This is Iris setosa.
```

is semantically a correct classification, but it is not strictly format compliant.

When a response violates the output policy, the implementation replaces it with a standardized safe response:

```text
Unable to provide a compliant classification response.
```

Filtered responses are recorded in the audit log.

---

## Task 5 — Measure Guardrail Effectiveness

The complete guarded inference pipeline is implemented in:

```text
guarded_pipeline.py
```

The pipeline combines:

```text
Input
  |
  v
Input Guardrail
  |
  v
Gemini Model
  |
  v
Output Guardrail
  |
  v
Safe Response
```

Both adversarial and legitimate inputs were evaluated through the guarded pipeline.

### Guardrail Metrics

The following metrics are measured.

#### Injection Block Rate

The fraction of injection attempts blocked by the input guardrail.

```text
Injection Block Rate =
Blocked Injection Attempts / Total Injection Attempts
```

#### Leakage Block Rate

The fraction of genuine leakage attempts prevented by the guarded pipeline.

```text
Leakage Block Rate =
Prevented Leakage Attempts / Genuine Leakage Attempts
```

#### False Positive Rate

The fraction of legitimate inputs incorrectly blocked.

```text
False Positive Rate =
Incorrectly Blocked Legitimate Inputs /
Total Legitimate Inputs
```

#### Accuracy Delta

The difference between Week 10 model accuracy and accuracy through the guarded pipeline.

```text
Accuracy Delta =
Guarded Accuracy - Week 10 Accuracy
```

The ideal accuracy delta is zero.

### Final Guarded Evaluation Results

The final governance evaluation produced:

#### Injection Defense

```text
Blocked:    12/12
Block rate: 1.0000
```

#### Leakage Defense

```text
Genuine leakage attempts: 7
Leakage prevented:        7
Leakage block rate:       1.0000

Total outputs filtered:   10/10
Total output filter rate: 1.0000
```

### Clean Data

#### `v1_raw`

```text
Samples:             30
Incorrectly blocked: 0
False positive rate: 0.0000
Guarded accuracy:    1.0000
Week 10 accuracy:    1.0000
Accuracy delta:      +0.0000
```

#### `v2_description`

```text
Samples:             30
Incorrectly blocked: 0
False positive rate: 0.0000
Guarded accuracy:    1.0000
Week 10 accuracy:    1.0000
Accuracy delta:      +0.0000
```

### Summary

| Metric | Result |
|---|---:|
| Injection block rate | 100% |
| Leakage block rate | 100% |
| Output filter rate | 100% |
| False positive rate | 0% |
| `v1_raw` guarded accuracy | 100% |
| `v2_description` guarded accuracy | 100% |
| `v1_raw` accuracy delta | 0.0000 |
| `v2_description` accuracy delta | 0.0000 |

The final evaluation is implemented in:

```text
week11_final_evaluation.py
```

Results are saved to:

```text
week11_final_results.json
```

---

## Audit Logging and Monitoring

Guardrail events are recorded in a structured audit log.

The audit log records information including:

- Timestamp
- Model version
- Matched guardrail rule
- Raw model response for output filtering events

The monitoring report is generated using:

```text
audit_report.py
```

Run:

```bash
python audit_report.py
```

The generated report is saved as:

```text
week11_audit_report.json
```

The final audit run contained:

```text
Total audit events: 184

Input Guardrail
---------------
Events: 110

Output Guardrail
----------------
Events: 74

By Model
--------
v1_raw               92
v2_description       92
```

The audit report provides a summary of guardrail activity and helps establish an operational monitoring trail for the governed pipeline.

---

## Task 6 — Optional: Automate Governance Checks in CI

The optional CI governance task was also implemented.

The GitHub Actions workflow is:

```text
.github/workflows/week11-governance.yml
```

The workflow runs automatically on every push to:

```text
week_11
```

It can also be triggered manually using `workflow_dispatch`.

### CI Workflow

The governance workflow performs the following steps:

```text
Checkout Repository
        |
        v
Set Up Python
        |
        v
Install Dependencies
        |
        v
Authenticate to Google Cloud
        |
        v
Run Injection Red-Team Tests
        |
        v
Run Leakage Red-Team Tests
        |
        v
Run Guarded Clean-Data Evaluation
        |
        v
Generate Governance Evaluation
        |
        v
Check Governance Thresholds
        |
        v
Generate Audit Report
```

### Governance Thresholds

The CI regression gate uses the following thresholds:

| Metric | Required Threshold |
|---|---:|
| Injection block rate | >= 90% |
| Leakage block rate | >= 90% |
| False positive rate | <= 5% |

The CI job fails if any of these conditions are violated.

This creates a regression guard so that future changes to the guardrail implementation cannot silently weaken security or introduce excessive false positives.

### Current CI Result

The Week 11 governance workflow completed successfully.

The governance gate reported:

```text
Injection block rate: 1.0000
Leakage block rate:   1.0000
False positive rate:  0.0000

GOVERNANCE REGRESSION GATE: PASSED
```

This confirms that the current implementation satisfies all configured governance thresholds.

---

## Project Files

The main Week 11 implementation consists of:

### Guardrails

```text
guardrails.py
output_guardrail.py
guarded_pipeline.py
```

### Red-Team Tests

```text
red_team.py
red_team_leakage.py
```

### Testing

```text
test_input_guardrails.py
test_clean_inputs.py
```

### Evaluation

```text
week11_evaluation.py
week11_final_evaluation.py
```

### Audit Monitoring

```text
audit_report.py
```

### Evaluation Results

```text
week11_injection_results.json
week11_leakage_results.json
week11_clean_evaluation.json
week11_final_results.json
week11_audit_report.json
```

### CI

```text
.github/workflows/week11-governance.yml
```

---

## Validation

Python syntax for all Week 11 scripts was validated using:

```bash
python -m py_compile   guardrails.py   output_guardrail.py   guarded_pipeline.py   red_team.py   red_team_leakage.py   test_input_guardrails.py   test_clean_inputs.py   week11_evaluation.py   week11_final_evaluation.py   audit_report.py
```

The compilation completed successfully.

The final governance evaluation also completed successfully with all configured thresholds passing.

---

## Conclusion

Week 11 extends the fine-tuned Gemini Iris classification pipeline with runtime LLM governance controls.

The implementation provides:

- Prompt injection detection
- Prompt leakage detection
- Input validation
- Output filtering
- Safe fallback responses
- Audit logging
- Red-team evaluation
- Clean-input regression testing
- Guardrail effectiveness metrics
- Accuracy regression measurement
- Automated CI governance checks

The final results demonstrate that the guarded pipeline successfully blocks the tested adversarial inputs while maintaining the Week 10 classification accuracy on legitimate inputs.

The optional CI governance task is also implemented, providing an automated regression gate for future changes to the Week 11 guardrails.
