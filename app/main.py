from contextlib import asynccontextmanager
import os
import secrets
import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from app.database import init_db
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
    version="0.2.0",
    description="A safe, tool-using clinic operations assistant prototype.",
)

# Local web development origins. Production deployments must set an explicit
# comma-separated CLINICOS_CORS_ORIGINS allowlist; wildcard origins are rejected.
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

app.router.lifespan_context = lifespan

_pending_confirmations = {}
_local_model = None


@app.get("/health")
def health():
    return {"status": "ok", "service": "ClinicOS API", "version": "0.2.0"}


@app.get("/tools")
def get_tools():
    return {
        name: {
            "arguments_schema": schema.model_json_schema(),
            "requires_confirmation": requires_confirmation,
        }
        for name, (schema, _, requires_confirmation) in TOOL_CONFIG.items()
    }


@app.post("/agent/parse", response_model=AgentProposal)
def parse_agent_message(request: AgentMessageRequest):
    global _local_model
    from app.agent import validate_agent_proposal
    from app.llm import LocalHuggingFaceModel, ModelOutputError

    if _local_model is None:
        _local_model = LocalHuggingFaceModel()
    try:
        proposal = _local_model.propose(request.message)
        return validate_agent_proposal(proposal)
    except (ModelOutputError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/agent/proposals/validate", response_model=AgentProposal)
def validate_proposal(proposal: AgentProposal):
    from app.agent import validate_agent_proposal

    return validate_agent_proposal(proposal)


@app.post("/tools/execute", response_model=ToolExecutionResponse)
def execute_tool(request: ToolExecutionRequest):
    schema, function, requires_confirmation = TOOL_CONFIG[request.tool]
    try:
        args = schema.model_validate(request.arguments)
    except ValidationError as exc:
        return ToolExecutionResponse(
            status="error", tool=request.tool, message=str(exc)
        )

    if requires_confirmation:
        if request.confirmation_token is None:
            token = secrets.token_urlsafe(24)
            _pending_confirmations[token] = {
                "tool": request.tool,
                "arguments": args.model_dump(mode="json"),
                "expires_at": time.monotonic() + 300,
            }
            return ToolExecutionResponse(
                status="confirmation_required",
                tool=request.tool,
                confirmation_token=token,
                message="Review the action and submit this token to confirm within five minutes.",
            )

        pending = _pending_confirmations.pop(request.confirmation_token, None)
        if (
            pending is None
            or pending["expires_at"] < time.monotonic()
            or pending["tool"] != request.tool
            or pending["arguments"] != args.model_dump(mode="json")
        ):
            return ToolExecutionResponse(
                status="error",
                tool=request.tool,
                message="Confirmation token is invalid, expired, or does not match this action.",
            )
    elif request.confirmation_token is not None:
        return ToolExecutionResponse(
            status="error",
            tool=request.tool,
            message="This read-only tool does not accept a confirmation token.",
        )

    try:
        result = function(args)
        return ToolExecutionResponse(status="success", tool=request.tool, result=result)
    except ToolError as exc:
        return ToolExecutionResponse(status="error", tool=request.tool, message=str(exc))
