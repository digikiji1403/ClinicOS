from pydantic import ValidationError

from app.registry import TOOL_CONFIG
from app.schemas import AgentProposal


def validate_agent_proposal(proposal: AgentProposal) -> AgentProposal:
    """Apply backend-owned schema and confirmation rules to an untrusted proposal."""
    if proposal.requires_clarification:
        if proposal.tool is not None:
            return AgentProposal(
                intent=proposal.intent,
                requires_clarification=True,
                clarification_question=proposal.clarification_question
                or "Could you clarify the missing details?",
                reason=proposal.reason,
            )
        return proposal.model_copy(
            update={
                "arguments": {},
                "requires_confirmation": False,
                "clarification_question": proposal.clarification_question
                or "Could you provide the missing details?"
            }
        )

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
            arguments={},
            requires_clarification=True,
            clarification_question="I need a few more details before I can proceed.",
            requires_confirmation=requires_confirmation,
            reason="The proposed arguments did not satisfy the tool schema.",
        )

    return proposal.model_copy(update={"requires_confirmation": requires_confirmation})
