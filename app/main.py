from contextlib import asynccontextmanager
import os
import secrets

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from app.database import (
    consume_confirmation,
    create_confirmation,
    init_db,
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
    return {"status": "ok", "service": "ClinicOS API", "version": "0.3.0"}


@app.get("/tools")
def get_tools():
    return {
        name: {
            "arguments_schema": schema.model_json_schema(),
            "requires_confirmation": requires_confirmation,
        }
        for name, (schema, _, requires_confirmation) in TOOL_CONFIG.items()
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
