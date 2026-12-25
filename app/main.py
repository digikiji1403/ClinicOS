from contextlib import asynccontextmanager
import secrets
import time

from fastapi import FastAPI
from pydantic import ValidationError

from app.database import init_db
from app.schemas import (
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
    version="0.1.0",
    description="A safe, tool-using clinic operations assistant prototype.",
    lifespan=lifespan,
)

_pending_confirmations = {}


@app.get("/health")
def health():
    return {"status": "ok", "service": "ClinicOS API", "version": "0.1.0"}


@app.get("/tools")
def get_tools():
    return {
        name: {
            "arguments_schema": schema.model_json_schema(),
            "requires_confirmation": requires_confirmation,
        }
        for name, (schema, _, requires_confirmation) in TOOL_CONFIG.items()
    }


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
