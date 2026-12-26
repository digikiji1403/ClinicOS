# ClinicOS Engineering Roadmap

## Current milestone — local product foundation

- [x] Fine-tuned Qwen3-1.7B LoRA adapter and held-out evaluation report generated locally.
- [x] FastAPI tool proposal, strict Pydantic validation, and backend-owned confirmation policy.
- [x] React + TypeScript + Vite clinic operations dashboard.
- [x] Frontend production build included in GitHub Actions.
- [x] Explicit CORS allowlist for local frontend origins.
- [x] Persistent, hashed, one-time confirmation tokens with five-minute expiry.
- [x] Operational audit event table and read-only audit feed.
- [x] Read-only appointment, patient, doctor, and dashboard summary APIs.
- [x] SQLite indexes for appointment date, doctor slot, and patient queries.
- [ ] Verify latest backend and frontend CI run is green.
- [ ] Run the updated frontend and API together on the developer workstation.
- [ ] Replace all remaining illustrative frontend sections with live API data.

## Production architecture milestones

### Identity and tenant security
- [ ] User registration/invitation, secure login, refresh-token rotation, logout, password reset, MFA-ready design.
- [ ] Workspace/clinic tenancy and membership roles (owner, admin, scheduler, read-only).
- [ ] Enforce tenant scope at repository/query boundaries, not only at route handlers.
- [ ] Add object-level authorization and negative cross-tenant tests.

### Persistence and data integrity
- [ ] Move operational data to PostgreSQL.
- [ ] Adopt SQLAlchemy 2.x and Alembic migrations; SQLite remains test-only.
- [ ] Add unique constraints for doctor/time-slot conflicts and transaction-safe scheduling.
- [ ] Add backup/restore procedures, migration tests, and retention policies.

### AI inference and performance
- [ ] Profile cold-start, tokenization, generation, queue wait, and end-to-end p50/p95/p99 latency.
- [ ] Add explicit inference concurrency limits and bounded request queue.
- [ ] Add model warmup, readiness state, timeout handling, and graceful overload responses.
- [ ] Evaluate quantization/serving options on target hardware; preserve the official held-out benchmark.
- [ ] Add structured tracing and model/version metadata to every proposal.

### Product workflows
- [ ] Fully live appointments, patients, provider, availability, and activity views.
- [ ] Search, filtering, pagination, create/edit/cancel forms, and robust empty/error states.
- [ ] Durable audit trail with authenticated actor, tenant, action, outcome, and correlation ID.
- [ ] Human-readable confirmation summary before any write action.

### Operations and release
- [ ] Docker images and local Compose stack for API, frontend, PostgreSQL, and Redis.
- [ ] CI: tests, type checks, lint, dependency scanning, container build, migration checks.
- [ ] Observability: metrics, traces, structured logs, alerts, health/readiness probes.
- [ ] Load, concurrency, failure-recovery, and security tests.
- [ ] Deployment runbook, secrets management, TLS, backup verification, and rollback procedure.
- [ ] Privacy/legal/regulatory review before real clinic use.

## Explicit scope boundary

ClinicOS is an administrative operations assistant only. It must not provide diagnosis, triage, treatment, or medication recommendations. All current records are synthetic. It is not production-ready until the blockers above are closed and independently verified.
