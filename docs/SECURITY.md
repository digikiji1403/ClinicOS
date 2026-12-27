# ClinicOS Security and Safety Boundaries

ClinicOS is currently a local, synthetic-data software prototype. It is not approved for production clinic workflows or real patient data.

## Non-negotiable boundaries

- Use fictional synthetic records only. Never enter real patient names, contact details, medical records, or protected health information.
- Do not implement diagnosis, symptom triage, treatment, medication recommendations, or clinical decision support.
- The model may propose a tool call; only the backend registry defines callable tools.
- Validate every model argument against strict Pydantic schemas before execution.
- The backend, not the model, decides whether an action requires confirmation.
- Write actions use cryptographically random, one-time confirmation tokens. Only a SHA-256 token hash is persisted; the token is bound to canonical tool arguments, expires after five minutes, and is consumed on the first confirmation attempt.
- Operational events are recorded in a local SQLite audit table. Audit details intentionally avoid raw user prompts and patient names.

## Implemented safeguards

- Explicit CORS origin allowlist; only exact loopback origins and configured HTTPS origins are accepted. Wildcards, null origins, remote HTTP origins, and origin paths are rejected.
- The supported API launcher binds to 127.0.0.1 by default and refuses non-loopback binds unless an explicit override is set.
- Pydantic v2 request models reject unknown fields and cap prompt text, confirmation tokens, and nested tool argument sizes.
- Request metrics are stored in SQLite: method, path, status, latency, body size, and a truncated SHA-256 prompt fingerprint. Raw prompts are not persisted in the metrics table.
- SQLite foreign keys and busy timeout are enabled.
- Appointment lookup indexes support common date, doctor-slot, and patient queries.
- Confirmation tokens persist across API restarts and are atomically consumed.
- Read-only API endpoints expose synthetic appointment, patient, doctor, and summary data.
- Audit feed is available for local development inspection.

## Production blockers

The following are not implemented and must be completed before any internet-facing deployment:

- User authentication, session management, MFA, and role-based access control. CORS is a browser policy, not authentication. Any tunnel that makes the API reachable must enforce authenticated access at the tunnel or gateway.
- Tenant/workspace isolation enforced at every database query and write.
- PostgreSQL as the authoritative database, Alembic migrations, backup/restore, and tested disaster recovery.
- Durable audit retention policy, tamper-evident storage, actor identity, and administrative access controls.
- Distributed rate limits, abuse controls, secrets management, TLS termination, security headers, and vulnerability scanning.
- Model-serving isolation, concurrency limits across workers, queueing, model warmup, and production latency SLOs.
- Privacy, legal, regulatory, and security review appropriate to the deployment jurisdiction.

## Safe deployment rule

Do not expose this prototype to the public internet, connect real clinic systems, or process PHI. The audit endpoint, request-metrics endpoint, and operational APIs are currently unauthenticated. A trusted CORS origin does not authorize a caller, and a local tunnel does not make these endpoints safe by itself. Only use a tunnel with an authenticated access layer and synthetic data. A polished frontend does not change these limitations.
