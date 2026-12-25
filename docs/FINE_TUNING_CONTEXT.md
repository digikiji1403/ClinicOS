# ClinicOS — Fine-Tuning Project Context

**Status:** Living project specification  
**Version:** 0.2  
**Last updated:** 2026-12-25

This document is the source of truth for the project's fine-tuning objective, data policy, training plan, and evaluation. If implementation decisions conflict with this document, update this document deliberately before changing the implementation.

---

## 1. Project definition

ClinicOS is a clinic-operations assistant that converts ordinary language into safe, structured requests to a small set of backend functions.

Example user request:

> "Move Rahul's appointment with Dr. Sharma to 5 PM tomorrow."

The model should identify the intent, select the correct tool, extract arguments, and decide whether clarification or confirmation is needed.

**This is not a medical diagnosis system.** It does not recommend treatment, interpret symptoms, or make clinical decisions. It is an administrative workflow demonstration using synthetic data only.

## 2. Fine-tuning objective

We are not fine-tuning a model to memorize clinic facts or to generate unrestricted answers. We are fine-tuning a model to become a more reliable **intent-and-tool-routing component**.

The model should learn to:

1. Classify the user's operational intent.
2. Select the correct available tool.
3. Extract arguments into a strict JSON structure.
4. Recognize missing or ambiguous information.
5. Handle multi-turn references such as "move it to 5 instead".
6. Understand common English and Hinglish phrasing.
7. Request confirmation before consequential actions.
8. Refuse or safely redirect unsupported requests.

The backend remains authoritative for validation, authorization, availability, and execution.

## 3. Planned tool surface

Initial tool set (keep deliberately small):

- `create_appointment`
- `reschedule_appointment`
- `cancel_appointment`
- `list_appointments`
- `check_doctor_availability`
- `find_patient`

Tools must have explicit typed arguments and predictable return values. The model may propose a call; it must never directly mutate the database.

## 4. Model output contract

The fine-tuned model should emit one machine-parseable JSON object matching this conceptual schema:

```json
{
  "intent": "reschedule_appointment",
  "tool": "reschedule_appointment",
  "arguments": {
    "patient_name": "Rahul",
    "doctor_name": "Dr. Sharma",
    "date": "2026-12-26",
    "new_time": "17:00"
  },
  "requires_clarification": false,
  "clarification_question": null,
  "requires_confirmation": true,
  "reason": "Rescheduling changes an existing appointment."
}
```

Implementation requirements:

- Use a versioned Pydantic schema as the runtime source of truth.
- Validate model output before any tool is called.
- Reject unknown tools, invalid fields, malformed JSON, and impossible values.
- Resolve relative dates against an explicit injected reference date/time and timezone; never let the model silently guess the current date.
- If required information is missing, ask a focused clarification question instead of inventing values.
- Require confirmation before cancellation and before committing appointment creation/rescheduling.
- Enforce user permissions and clinic business rules in backend code.

## 5. Dataset strategy

### 5.1 Primary dataset: purpose-built synthetic instruction data

We will create our own versioned dataset rather than depend on a public clinical conversation corpus. This is intentional:

- The task is operational tool routing, not clinical language understanding.
- We need exact ground-truth tool names and argument values.
- We need to control ambiguity, missing-field, confirmation, and safety labels.
- We should not need real patient records or sensitive information.

All patient names, doctors, dates, phone numbers, and appointment records in examples must be fictional. Prefer obviously synthetic names and reserved/example contact details. Never import real patient data.

### 5.2 Dataset format

Canonical format: JSONL, one example per line, using chat messages and a structured assistant target. Store raw examples in `data/` only when they are safe to commit; generated datasets should be reproducible from scripts and seeds.

Conceptual record:

```json
{
  "id": "sft_000001",
  "split_group": "template_appointment_reschedule_01",
  "category": "reschedule",
  "language": "en",
  "messages": [
    {"role": "system", "content": "You are the ClinicOS routing model. Return only the required JSON object."},
    {"role": "user", "content": "Move Alex's appointment with Dr. Rao to 5 PM tomorrow."}
  ],
  "target": {
    "intent": "reschedule_appointment",
    "tool": "reschedule_appointment",
    "arguments": {
      "patient_name": "Alex",
      "doctor_name": "Dr. Rao",
      "date": "2026-12-26",
      "new_time": "17:00"
    },
    "requires_clarification": false,
    "clarification_question": null,
    "requires_confirmation": true
  }
}
```

The production training serializer will convert `messages` and `target` into the selected model's chat template. Keep the target as structured data until serialization so it can be validated independently.

### 5.3 Initial dataset size (target, not a claim)

Initial SFT target: **2,000–3,000 examples** after validation.

Suggested category allocation:

| Category | Approx. share | What it teaches |
|---|---:|---|
| Create appointment | 15% | Patient, doctor, date/time extraction |
| Reschedule | 15% | Existing appointment references and new slot |
| Cancel | 10% | Correct routing and confirmation requirement |
| List appointments | 10% | Filters, date ranges, doctor/patient |
| Doctor availability | 10% | Availability query and missing constraints |
| Find patient | 8% | Safe lookup and disambiguation |
| Missing/ambiguous fields | 12% | Ask clarification; do not hallucinate |
| Multi-turn context | 10% | Resolve "it", "that one", changed time/date |
| Hinglish / colloquial language | 5% | Robust phrasing across language variants |
| Unsupported / unsafe requests | 5% | Out-of-scope handling and safe refusal |

These proportions are an initial design. We will revise them after baseline error analysis.

### 5.4 Data quality rules

- Generate examples from explicit templates and controlled variations, not unconstrained bulk prompting alone.
- Validate every target against the Pydantic schema and tool registry.
- Deduplicate normalized user requests and near-identical templates.
- Keep a human-reviewed golden set.
- Include positive, negative, ambiguous, and adversarial examples.
- Avoid leaking the same template, names, or near-duplicate phrasing across train and test.
- Split by `split_group` or source template before generating variants; never randomly split near-duplicates.
- Record generator version, seed, schema version, and dataset version.
- Keep a data card documenting provenance, intended use, limitations, and checks.

### 5.5 Train / validation / test

Initial split target:

- Train: 80%
- Validation: 10%
- Test: 10%

The split must be group-aware, not merely random. Keep a separate manually curated challenge set of 100–200 cases for edge cases. The final test/challenge set must not be used to generate training examples or tune prompts.

Suggested first evaluation set: 300–500 held-out examples, with category-level reporting.

### 5.6 Public datasets

No external patient or clinical dataset is required for the first version. We may later evaluate general language robustness using suitable public, licensed, non-sensitive data, but it must not replace our task-specific gold labels. Any external dataset requires a documented license/provenance review before use.

## 6. Training strategy

### Phase 0 — Baseline before fine-tuning

- Implement the tool schema and deterministic backend.
- Run a capable base instruct model with prompting and structured output.
- Log request, model output, validation result, selected tool, execution result, and user correction (using synthetic/demo records).
- Build an initial evaluation harness.

This establishes whether fine-tuning actually improves the task.

### Phase 1 — Supervised fine-tuning (SFT) with LoRA/QLoRA

Primary experiment:

- Choose a small Qwen-family instruct checkpoint after hardware inspection.
- Use the same base checkpoint for baseline and fine-tuned comparison.
- Apply LoRA; use QLoRA (4-bit frozen base + trainable low-rank adapters) if GPU memory requires it.
- Train on the validated synthetic SFT dataset.
- Save adapter, tokenizer/config metadata, training config, dataset version, and metrics.
- Keep a reproducible run manifest.

Conceptual parameter update:

`W_finetuned = W_base + ΔW`, where `ΔW = B A` is a low-rank trainable update. The base weights remain frozen during LoRA training.

Do not lock batch size, sequence length, rank, learning rate, or model size until GPU/VRAM is known. Start with a small pilot run and adjust based on measured memory and validation performance.

### Phase 2 — Error analysis and iteration

Compare base and fine-tuned model on the exact same held-out examples. Inspect failures by category. Add new training examples only from training-side failure analysis; do not train on the test set.

### Phase 3 — Optional preference tuning (DPO)

DPO is a later experiment, not a prerequisite. Only proceed if we have meaningful chosen/rejected pairs reviewed against explicit rules.

Example preference:
- Chosen: asks for confirmation before cancelling.
- Rejected: immediately invokes cancellation.

Do not fabricate preference labels merely to claim DPO was used. If SFT already meets the target and preference data is weak, document DPO as out of scope.

## 7. Evaluation plan

Report base vs SFT model on the same held-out set.

Required metrics:

- Intent accuracy
- Tool selection accuracy
- Exact-match argument accuracy
- Per-field argument accuracy
- Clarification decision precision/recall
- Confirmation compliance
- Valid JSON / schema-valid output rate
- End-to-end task completion rate
- Unsupported-tool invocation rate (target: zero)
- Latency and token usage

Report overall and per-category results, sample counts, model/checkpoint IDs, dataset version, and evaluation code version. Never invent or round results to make the fine-tuned model look better. Include representative failures and limitations.

## 8. Safety and privacy boundary

- Synthetic data only for the initial project.
- No real patient names, phone numbers, addresses, medical records, or protected health information.
- No diagnosis, triage, treatment, medication, or clinical recommendation functionality.
- No autonomous destructive action.
- Confirmation and backend authorization are mandatory for consequential operations.
- Model output is untrusted input; validate it like any external request.
- Tool execution must be logged and auditable.

## 9. Demo requirements

The interviewer-facing demo should show:

1. A natural-language request.
2. Model's structured intent/tool/argument output.
3. Backend validation and confirmation gate.
4. Actual Python function execution against synthetic records.
5. Result and execution trace.
6. Base-vs-fine-tuned comparison on a fixed evaluation set.
7. Dataset and training-run metadata, including loss curves only when produced by real runs.

The UI must clearly distinguish actual measured training/evaluation results from illustrative placeholders.

## 10. Planned stack

- Python
- FastAPI for API and tool execution
- SQLite for local-first prototype; PostgreSQL if/when needed
- Pydantic for contracts and validation
- Qwen-family instruct model (exact checkpoint pending hardware check)
- PyTorch
- Hugging Face Transformers and Datasets
- PEFT for LoRA
- TRL for SFT and optional DPO
- bitsandbytes for 4-bit QLoRA where supported
- Streamlit for the first demonstration UI
- pytest for tests
- MLflow or a lightweight run manifest for experiment tracking (choose after the first training pilot)

No paid API or hosted GPU dependency is assumed. Local training feasibility depends on the user's actual hardware; free notebook/compute options may be evaluated if local VRAM is insufficient.

## 11. Hardware and open decisions

Hardware confirmed: NVIDIA GeForce RTX 4060 with 8 GB VRAM and 16 GB system RAM.

Current inference checkpoint candidate: `Qwen/Qwen2.5-1.5B-Instruct`. It is a starting candidate, not a final benchmarked selection. The model is loaded lazily through Transformers and can be overridden with `CLINICOS_MODEL_ID`.

Remaining decisions before training:
1. Training environment (local Windows/WSL, Linux, or free hosted notebook).
2. Exact PyTorch/CUDA build and whether the selected environment supports the required quantization stack.
3. Exact chat template and training serialization.
4. Whether the first demo remains English-only or includes Hinglish from v1.

The initial model adapter and synthetic dataset generator are implemented, but no model evaluation or fine-tuning run has been completed.

Until hardware is known, model size and training hyperparameters remain intentionally provisional.

## 12. Definition of success

The project is successful when it demonstrates, reproducibly:

- A working agent that calls real Python functions through validated tool contracts.
- A documented synthetic dataset with provenance and leakage-aware splits.
- A reproducible LoRA/QLoRA SFT run.
- A fair base-vs-fine-tuned benchmark showing where fine-tuning helps and where it does not.
- Safe handling of missing information, ambiguity, and consequential actions.
- A clear technical explanation of dataset construction, training, evaluation, and limitations.

**The project is not successful merely because a model was trained or a dashboard displays a loss curve.**
