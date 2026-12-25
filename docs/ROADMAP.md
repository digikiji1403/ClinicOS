# ClinicOS Build Roadmap

## Phase 0 — Specification
- [x] Define the fine-tuning objective and data policy.
- [x] Define initial tools and structured output contract.
- [x] Confirm hardware: RTX 4060 8 GB VRAM, 16 GB system RAM.
- [ ] Confirm training environment (local Windows vs free hosted GPU).
- [x] Define v1 tool schemas in Pydantic.

## Phase 1 — Working baseline agent
- [ ] Create project environment and dependency setup.
- [x] Implement Pydantic tool contracts.
- [x] Implement synthetic SQLite database and fictional seed records.
- [x] Implement the six initial Python tools.
- [x] Implement local Hugging Face model adapter and structured-output validation.
- [x] Add clarification handling and one-time, action-bound confirmation tokens.
- [ ] Add tests for every tool and safety gate.

## Phase 2 — Observability and dataset
- [ ] Log synthetic conversations and tool traces.
- [x] Build deterministic synthetic dataset generator.
- [x] Validate generated targets against Pydantic schemas.
- [x] Create template-group-aware train/validation/test splits.
- [ ] Add automated near-duplicate detection.
- [x] Generate initial dataset data card.
- [ ] Create manually reviewed challenge set.

## Phase 3 — Fine-tuning
- [x] Implement baseline evaluation harness.
- [ ] Run baseline evaluation and record actual metrics.
- [ ] Select checkpoint based on hardware.
- [ ] Run a small LoRA/QLoRA pilot.
- [ ] Train SFT adapter.
- [ ] Evaluate against the untouched held-out set.
- [ ] Analyze failures and run controlled iteration.

## Phase 4 — Demonstration
- [x] Build initial Streamlit demo.
- [ ] Show tool traces and confirmation gates.
- [ ] Show real training metadata and base-vs-tuned metrics.
- [ ] Document setup, reproducibility, limitations, and screenshots.

## Phase 5 — Optional research extension
- [ ] Collect reviewed preference pairs.
- [ ] Run DPO only if the preference dataset is meaningful.
- [ ] Compare SFT vs SFT+DPO.
