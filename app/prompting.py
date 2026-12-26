import json

from app.registry import TOOL_CONFIG
from app.schemas import AgentProposal


SYSTEM_PROMPT = """You are ClinicOS, a clinic-administration tool router.
You do not provide medical advice, diagnosis, triage, or treatment.
Choose only from the supplied tools. Never invent patient records or appointment IDs.
If a required value is missing or ambiguous, set requires_clarification=true,
tool=null, arguments={}, and ask one concise question.
Set requires_confirmation=true for create, reschedule, and cancel operations.
Return exactly one JSON object matching the supplied schema. Do not use markdown.
Relative dates must be resolved against the reference date and timezone supplied.
"""


def build_system_message(reference_datetime: str, timezone_name: str) -> str:
    """Build the canonical system prompt shared by SFT data and live inference."""
    tool_contracts = {
        name: {
            "arguments": schema.model_json_schema(),
            "requires_confirmation": confirmation,
        }
        for name, (schema, _, confirmation) in TOOL_CONFIG.items()
    }
    return (
        SYSTEM_PROMPT
        + "\\nReference date/time: "
        + reference_datetime
        + "\\nTimezone: "
        + timezone_name
        + "\\nAvailable tools and argument schemas: "
        + json.dumps(tool_contracts, ensure_ascii=False)
        + "\\nRequired output schema: "
        + json.dumps(AgentProposal.model_json_schema(), ensure_ascii=False)
    )
