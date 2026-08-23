# Week 10 – From MLOps to LLMOps: Fine-Tuning Gemini on the IRIS Pipeline

## Objective

This assignment extends the IRIS ML pipeline from traditional MLOps into LLMOps by applying supervised fine-tuning to a Gemini model using Vertex AI.

The experiment compares two representations of the same IRIS dataset:

- **v1 – Raw Feature Representation:** feature values are provided directly as text.
- **v2 – Natural Language Representation:** the same measurements are expressed as a natural-language description.

Both representations are used to fine-tune the same cost-efficient Gemini model with the same training configuration. The resulting models are evaluated on the same held-out test set.

---

## LLMOps Lifecycle

```text
IRIS Dataset
     │
     ▼
Data Preparation
     │
     ├───────────────┐
     ▼               ▼
v1 Raw             v2 Description
     │               │
     ▼               ▼
JSONL Dataset      JSONL Dataset
     │               │
     └───────┬───────┘
             ▼
      Upload to GCS
             │
             ▼
     Vertex AI Fine-Tuning
             │
       ┌─────┴─────┐
       ▼           ▼
   Gemini v1    Gemini v2
       │           │
       └─────┬─────┘
             ▼
       Held-out Test Set
             │
             ▼
       Model Evaluation
             │
             ├── Accuracy
             ├── Precision
             ├── Recall
             └── Format Compliance