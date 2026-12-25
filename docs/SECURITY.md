# ClinicOS Security and Safety Boundaries

ClinicOS is an educational prototype for administrative tool routing. It is not a production clinic system.

## Non-negotiable boundaries

- Use fictional synthetic records only.
- Never add real patient names, contact details, medical records, or protected health information.
- Do not implement diagnosis, symptom triage, treatment, or medication recommendations.
- The model may propose a tool call; only the backend registry defines callable tools.
- Validate all model arguments against Pydantic schemas before execution.
- The backend, not the model, decides whether an action requires confirmation.
- Create, reschedule, and cancel operations use a server-issued, one-time confirmation token bound to the exact tool and arguments. Tokens expire after five minutes.

## Current prototype limitations

- Authentication and per-user authorization are not implemented yet.
- Confirmation tokens are held in process memory; restarting the API invalidates pending confirmations.
- The API is intended for local demonstration with synthetic data, not internet exposure or real clinic use.
- Tool execution and model proposals are not yet persisted to an audit log.
- The model is untrusted. A valid JSON response is not proof that its interpretation is correct.

Before any real deployment, add identity, role-based authorization, durable audit logging, secure secret handling, rate limiting, database transaction hardening, privacy review, and security testing. Do not connect real patient systems to this prototype.
