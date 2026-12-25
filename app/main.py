from fastapi import FastAPI, HTTPException
from pydantic import ValidationError

from app.database import init_db
from app.schemas import (
    AgentMessageRequest,
    AgentProposal,
    CancelAppointmentArgs,
    CheckAvailabilityArgs,
    CreateAppointmentArgs,
    FindPatientArgs,
    ListAppointmentsArgs,
    RescheduleAppointmentArgs,
    ToolExecutionRequest,
    ToolExecutionResponse,
)
from app.tools import (
    ToolError,
    cancel_appointment,
    check_doctor_availability,
    create_appointment,
    find_patient,
    list_appointments,
    reschedule_appointment,
)

app = FastAPI(
    title="ClinicOS API",
    version="0.1.0",
    description="A safe, tool-using clinic operations assistant prototype.",
)

TOOL_CONFIG = {
    "create_appointment": (CreateAppointmentArgs, create_appointment, True),
    "reschedule_appointment": (RescheduleAppointmentArgs, reschedule_appointment, True),
    "cancel_appointment": (CancelAppointmentArgs, cancel_appointment, True),
    "list_appointments": (ListAppointmentsArgs, list_appointments, False),
    "check_doctor_availability": (CheckAvailabilityArgs, check_doctor_availability, False),
    "find_patient": (FindPatientArgs, find_patient, False),
}


@app.on_event("startup")
def startup():
    init_db()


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
    if proposal.requires_clarification:
        if not proposal.clarification_question:
            return AgentProposal(
                **{
                    **proposal.model_dump(),
                    "clarification_question": "Could you provide the missing details?",
                }
            )
        return proposal
    if proposal.tool is None:
        return AgentProposal(
            intent=proposal.intent,
            requires_clarification=True,
            clarification_question="What clinic operation would you like me to perform?",
        )
    schema, _, requires_confirmation = TOOL_CONFIG[proposal.tool]
    try:
        schema.model_validate(proposal.arguments)
    except ValidationError:
        return AgentProposal(
            intent=proposal.intent,
            tool=proposal.tool,
            requires_clarification=True,
            clarification_question="I need a few more details before I can proceed.",
            requires_confirmation=requires_confirmation,
            reason="The proposed arguments did not satisfy the tool schema.",
        )
    return AgentProposal(
        **{
            **proposal.model_dump(),
            "requires_confirmation": requires_confirmation,
        }
    )


@app.post("/tools/execute", response_model=ToolExecutionResponse)
def execute_tool(request: ToolExecutionRequest):
    schema, function, requires_confirmation = TOOL_CONFIG[request.tool]
    if requires_confirmation and not request.confirmed:
        return ToolExecutionResponse(
            status="confirmation_required",
            tool=request.tool,
            message="This action changes an appointment. Confirm before execution.",
        )
    try:
        args = schema.model_validate(request.arguments)
        result = function(args)
        return ToolExecutionResponse(status="success", tool=request.tool, result=result)
    except (ValidationError, ToolError) as exc:
        return ToolExecutionResponse(status="error", tool=request.tool, message=str(exc))


_agent_model = None


@app.post("/agent/parse", response_model=AgentProposal)
def parse_agent_message(request: AgentMessageRequest):
    """Ask the local instruct model for a proposal; never executes the proposal."""
    global _agent_model
    from app.agent import validate_agent_proposal
    from app.llm import LocalHuggingFaceModel, ModelOutputError

    if _agent_model is None:
        _agent_model = LocalHuggingFaceModel()
    try:
        proposal = _agent_model.propose(request.message)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ModelOutputError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return validate_agent_proposal(proposal)
