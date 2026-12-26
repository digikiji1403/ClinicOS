from contextlib import asynccontextmanager
import os
import secrets
from datetime import date

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from app.database import (
    consume_confirmation,
    create_confirmation,
    init_db,
    get_connection,
    list_audit_events,
    record_audit_event,
)
from app.schemas import (
    AgentMessageRequest,
    AgentProposal,
    ToolExecutionRequest,
    ToolExecutionResponse,
)
from app.registry import TOOL_CONFIG
from app.tools import ToolError


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="ClinicOS API",
    version="0.3.0",
    description="A safe, tool-using clinic operations assistant prototype.",
)

_default_origins = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173"
_allowed_origins = [
    origin.strip()
    for origin in os.getenv("CLINICOS_CORS_ORIGINS", _default_origins).split(",")
    if origin.strip()
]
if "*" in _allowed_origins:
    raise RuntimeError("CLINICOS_CORS_ORIGINS must list explicit origins; wildcard CORS is not allowed.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/health")
def health():
    return {"status": "ok", "service": "ClinicOS API", "version": "0.3.0", "model_loaded": bool(_local_model and _local_model.is_loaded)}


@app.get("/tools")
def get_tools():
    return {
        name: {
            "arguments_schema": schema.model_json_schema(),
            "requires_confirmation": requires_confirmation,
        }
        for name, (schema, _, requires_confirmation) in TOOL_CONFIG.items()
    }


@app.get("/appointments")
def get_appointments(
    appointment_date: date | None = None,
    patient_name: str | None = Query(default=None, max_length=100),
    doctor_name: str | None = Query(default=None, max_length=100),
):
    """Read-only appointment listing for the local synthetic-data workspace."""
    from app.schemas import ListAppointmentsArgs
    from app.tools import list_appointments

    args = ListAppointmentsArgs(
        appointment_date=appointment_date,
        patient_name=patient_name,
        doctor_name=doctor_name,
    )
    return {"data": list_appointments(args)}


@app.get("/patients")
def get_patients(q: str | None = Query(default=None, max_length=100)):
    with get_connection() as conn:
        if q:
            rows = conn.execute(
                "SELECT id, name FROM patients WHERE name LIKE ? ORDER BY name LIMIT 100",
                (f"%{q.strip()}%",),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, name FROM patients ORDER BY name LIMIT 100"
            ).fetchall()
    return {"data": [dict(row) for row in rows]}


@app.get("/doctors")
def get_doctors():
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, name, specialty FROM doctors ORDER BY name"
        ).fetchall()
    return {"data": [dict(row) for row in rows]}


@app.get("/dashboard/summary")
def get_dashboard_summary():
    today = date.today().isoformat()
    with get_connection() as conn:
        appointments_today = conn.execute(
            """SELECT COUNT(*) AS total FROM appointments
               WHERE appointment_date = ? AND status = 'scheduled'""",
            (today,),
        ).fetchone()["total"]
        patients_total = conn.execute("SELECT COUNT(*) AS total FROM patients").fetchone()["total"]
        doctors_total = conn.execute("SELECT COUNT(*) AS total FROM doctors").fetchone()["total"]
        upcoming_total = conn.execute(
            """SELECT COUNT(*) AS total FROM appointments
               WHERE appointment_date >= ? AND status = 'scheduled'""",
            (today,),
        ).fetchone()["total"]
    return {
        "appointments_today": appointments_today,
        "patients_total": patients_total,
        "doctors_total": doctors_total,
        "upcoming_appointments": upcoming_total,
        "as_of": today,
        "source": "synthetic_local_database",
    }


@app.get("/audit-events")
def get_audit_events(limit: int = Query(default=50, ge=1, le=200)):
    """Local-demo audit feed. Authentication/tenant scoping is not implemented yet."""
    return {"data": list_audit_events(limit)}


@app.post("/agent/parse", response_model=AgentProposal)
def parse_agent_message(request: AgentMessageRequest):
    from app.agent import validate_agent_proposal
    from app.llm import LocalHuggingFaceModel, ModelOutputError

    try:
        # Keep model loading lazy. FastAPI runs sync endpoints in its worker pool,
        # so generation does not block the event loop.
        model = get_local_model()
        proposal = model.propose(request.message)
        validated = validate_agent_proposal(proposal)
        record_audit_event(
            "proposal_created", validated.tool, "success",
            {"intent": validated.intent, "requires_confirmation": validated.requires_confirmation},
        )
        return validated
    except (ModelOutputError, RuntimeError) as exc:
        record_audit_event("proposal_created", None, "error", {"error_type": type(exc).__name__})
        raise HTTPException(status_code=503, detail=str(exc)) from exc


_local_model = None


def get_local_model():
    global _local_model
    if _local_model is None:
        from app.llm import LocalHuggingFaceModel
        _local_model = LocalHuggingFaceModel()
    return _local_model



@app.post("/agent/profile")
def profile_agent_prompt(request: AgentMessageRequest):
    """Run an explicit diagnostic prompt pass to estimate prefill cost."""
    try:
        return get_local_model().profile_prompt(request.message)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/agent/diagnostics")
def get_agent_diagnostics():
    model = _local_model
    return {
        "model_loaded": bool(model and model.is_loaded),
        "last_inference": model.last_inference_stats if model and model.is_loaded else None,
    }


@app.post("/agent/warmup")
def warmup_agent():
    """Explicitly load and warm the local model before a live demo."""
    try:
        model = get_local_model()
        return model.warmup()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/agent/proposals/validate", response_model=AgentProposal)
def validate_proposal(proposal: AgentProposal):
    from app.agent import validate_agent_proposal
    validated = validate_agent_proposal(proposal)
    record_audit_event("proposal_validated", validated.tool, "success", {"intent": validated.intent})
    return validated


@app.post("/tools/execute", response_model=ToolExecutionResponse)
def execute_tool(request: ToolExecutionRequest):
    schema, function, requires_confirmation = TOOL_CONFIG[request.tool]
    try:
        args = schema.model_validate(request.arguments)
    except ValidationError as exc:
        record_audit_event("tool_validation", request.tool, "rejected")
        return ToolExecutionResponse(status="error", tool=request.tool, message=str(exc))

    canonical_arguments = args.model_dump(mode="json")
    if requires_confirmation:
        if request.confirmation_token is None:
            token = secrets.token_urlsafe(32)
            create_confirmation(token, request.tool, canonical_arguments)
            record_audit_event("confirmation_issued", request.tool, "pending")
            return ToolExecutionResponse(
                status="confirmation_required",
                tool=request.tool,
                confirmation_token=token,
                message="Review the action and submit this token to confirm within five minutes.",
            )
        if not consume_confirmation(request.confirmation_token, request.tool, canonical_arguments):
            record_audit_event("confirmation_consumed", request.tool, "rejected")
            return ToolExecutionResponse(
                status="error",
                tool=request.tool,
                message="Confirmation token is invalid, expired, already used, or does not match this action.",
            )
    elif request.confirmation_token is not None:
        return ToolExecutionResponse(
            status="error",
            tool=request.tool,
            message="This read-only tool does not accept a confirmation token.",
        )

    try:
        result = function(args)
        record_audit_event("tool_executed", request.tool, "success")
        return ToolExecutionResponse(status="success", tool=request.tool, result=result)
    except ToolError as exc:
        record_audit_event("tool_executed", request.tool, "error", {"error": str(exc)})
        return ToolExecutionResponse(status="error", tool=request.tool, message=str(exc))
