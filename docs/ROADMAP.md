# ClinicOS Build Roadmap

## Phase 0 — Specification
- [x] Define the fine-tuning objective and data policy.
- [x] Define initial tools and structured output contract.
- [x] Confirm hardware: RTX 4060 8 GB VRAM, 16 GB system RAM.
- [ ] Confirm training environment (local Windows vs free hosted GPU).
- [x] Define v1 tool schemas in Pydantic.

## Phase 1 — Working baseline agent
- [x] Create project environment and dependency setup.
- [x] Implement Pydantic tool contracts.
- [x] Implement synthetic SQLite database and fictional seed records.
- [x] Implement the six initial Python tools.
- [x] Implement local Hugging Face model adapter and structured-output validation.
- [x] Add clarification handling and one-time, action-bound confirmation tokens.
- [ ] Expand tests to cover every tool and safety gate.

## Phase 2 — Observability and dataset
- [ ] Log synthetic conversations and tool traces.
- [x] Build deterministic synthetic dataset generator.
- [x] Validate generated targets against Pydantic schemas.
- [x] Create template-group-aware train/validation/test splits.
- [x] Add automated exact-prompt duplicate and split-leakage detection.
- [x] Generate initial dataset data card.
- [ ] Create manually reviewed challenge set.

## Phase 3 — Fine-tuning
- [x] Implement baseline evaluation harness.
- [ ] Run baseline evaluation locally and record actual metrics.
- [x] Select a provisional checkpoint based on confirmed hardware; local fit still needs verification.
- [ ] Run a small LoRA/QLoRA pilot.
- [ ] Train SFT adapter.
- [ ] Evaluate against the untouched held-out set.
- [ ] Analyze failures and run controlled iteration.

## Phase 4 — Demonstration
- [x] Build initial Streamlit demo.
- [x] Expand the UI with confirmation gates and a benchmark comparison dashboard.
- [x] Display benchmark metadata and base-vs-tuned metrics when evaluation reports exist.
- [ ] Document setup, reproducibility, limitations, and screenshots.

## Phase 5 — Optional research extension
- [ ] Collect reviewed preference pairs.
- [ ] Run DPO only if the preference dataset is meaningful.
- [ ] Compare SFT vs SFT+DPO.


## Latest implementation update — 2026-12-25
- [x] Replace deprecated FastAPI startup event with lifespan.
- [x] Add lazy-loaded `POST /agent/parse` endpoint used by the Streamlit UI.
- [x] Add automated dataset quality report at `runs/data_quality/report.json`.
- [x] Add initial reproducible LoRA SFT training script with assistant-only loss masking and optional Linux/WSL2 4-bit path.
- [ ] Verify the new changes through GitHub Actions and a local run.
- [ ] Verify the base checkpoint loads and benchmark it on the held-out test set.


## Benchmark dashboard update — 2026-12-25
- [x] Export per-example expected/predicted outputs and exact-match flags from evaluation.
- [x] Export reproducibility metadata with aggregate benchmark metrics.
- [x] Add Streamlit report comparison, category breakdown, failure review, and dataset quality status.
- [x] Verify the latest source changes with GitHub Actions: 17 tests passed.
- [ ] Run the model on local GPU and create the first real baseline report.
