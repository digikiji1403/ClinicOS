# ClinicOS Build Roadmap

## Phase 0 — Specification
- [x] Define the fine-tuning objective and data policy.
- [x] Define initial tools and structured output contract.
- [ ] Confirm hardware and training environment.
- [ ] Freeze v1 tool schemas.

## Phase 1 — Working baseline agent
- [ ] Create project environment and dependency setup.
- [ ] Implement Pydantic tool contracts.
- [ ] Implement synthetic clinic database and seed data.
- [ ] Implement appointment/patient Python functions.
- [ ] Implement model adapter and structured-output validation.
- [ ] Add confirmation and clarification flow.
- [ ] Add tests for every tool and safety gate.

## Phase 2 — Observability and dataset
- [ ] Log synthetic conversations and tool traces.
- [ ] Build deterministic dataset generator.
- [ ] Validate targets against schemas.
- [ ] Deduplicate and create group-aware train/validation/test splits.
- [ ] Create a manually reviewed challenge set and data card.

## Phase 3 — Fine-tuning
- [ ] Run baseline evaluation.
- [ ] Select checkpoint based on hardware.
- [ ] Run a small LoRA/QLoRA pilot.
- [ ] Train SFT adapter.
- [ ] Evaluate against the untouched held-out set.
- [ ] Analyze failures and run controlled iteration.

## Phase 4 — Demonstration
- [ ] Build Streamlit demo.
- [ ] Show tool traces and confirmation gates.
- [ ] Show real training metadata and base-vs-tuned metrics.
- [ ] Document setup, reproducibility, limitations, and screenshots.

## Phase 5 — Optional research extension
- [ ] Collect reviewed preference pairs.
- [ ] Run DPO only if the preference dataset is meaningful.
- [ ] Compare SFT vs SFT+DPO.
