from app.agent import validate_agent_proposal
from app.schemas import AgentProposal


def test_backend_overrides_model_confirmation_flag_for_read_tool():
    proposal = AgentProposal(
        intent="find_patient",
        tool="find_patient",
        arguments={"name": "Alex"},
        requires_confirmation=True,
    )
    validated = validate_agent_proposal(proposal)
    assert validated.requires_confirmation is False


def test_backend_enforces_confirmation_for_write_tool():
    proposal = AgentProposal(
        intent="cancel_appointment",
        tool="cancel_appointment",
        arguments={"appointment_id": 1001},
        requires_confirmation=False,
    )
    validated = validate_agent_proposal(proposal)
    assert validated.requires_confirmation is True


def test_invalid_tool_arguments_become_clarification():
    proposal = AgentProposal(
        intent="create_appointment",
        tool="create_appointment",
        arguments={"patient_name": "Alex Morgan"},
    )
    validated = validate_agent_proposal(proposal)
    assert validated.requires_clarification is True
    assert validated.arguments == {}
