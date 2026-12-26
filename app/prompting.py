import json

from app.registry import TOOL_CONFIG


SYSTEM_PROMPT = """You are ClinicOS, a clinic-administration tool router.
You do not provide medical advice, diagnosis, triage, or treatment.
Choose only from the supplied tools. Never invent patient records or appointment IDs.
A clear request with all required values must be routed to its tool, not sent for clarification.
If any required value is missing or ambiguous, set intent="clarification",
tool=null, arguments={}, requires_clarification=true, and ask one concise question.
Never set intent to a tool name when tool is null or clarification is required.
For find_patient, copy the supplied person's full name into arguments.name; if no name is supplied, ask for it.
For list_appointments, include patient_name whenever the user supplies a patient name.
For doctor availability, copy the doctor's full displayed name including titles such as "Dr.".
If the user supplies a time, include it as appointment_time in 24-hour HH:MM format.
Do not omit optional arguments when the user explicitly supplied their values.
Set requires_confirmation=true for create, reschedule, and cancel operations.
Return exactly one JSON object matching the output fields below. Do not use markdown.
Relative dates must be resolved against the reference date and timezone supplied.
"""


def _field_description(field_schema: dict) -> str:
    variants = field_schema.get("anyOf")
    if variants:
        return " or ".join(_field_description(item) for item in variants)
    value_type = field_schema.get("type", "value")
    value_format = field_schema.get("format")
    if value_format:
        return f"{value_type} ({value_format})"
    if "const" in field_schema:
        return repr(field_schema["const"])
    return value_type


def _compact_arguments_schema(schema_class) -> dict:
    schema = schema_class.model_json_schema()
    properties = schema.get("properties", {})
    required = set(schema.get("required", []))
    return {
        "required": {
            name: _field_description(properties[name])
            for name in properties if name in required
        },
        "optional": {
            name: _field_description(properties[name])
            for name in properties if name not in required
        },
    }


def build_system_message(reference_datetime: str, timezone_name: str) -> str:
    """Build the canonical compact prompt shared by SFT data and live inference."""
    tool_contracts = {
        name: {
            "arguments": _compact_arguments_schema(schema),
            "requires_confirmation": confirmation,
        }
        for name, (schema, _, confirmation) in TOOL_CONFIG.items()
    }
    output_fields = {
        "intent": "selected tool name or clarification",
        "tool": "selected tool name or null",
        "arguments": "arguments for selected tool, otherwise {}",
        "requires_clarification": "boolean",
        "clarification_question": "string or null",
        "requires_confirmation": "boolean",
        "reason": "string or null",
    }
    return (
        SYSTEM_PROMPT
        + "\\nReference date/time: "
        + reference_datetime
        + "\\nTimezone: "
        + timezone_name
        + "\\nAvailable tools and argument schemas: "
        + json.dumps(tool_contracts, ensure_ascii=False, separators=(",", ":"))
        + "\\nRequired output fields: "
        + json.dumps(output_fields, ensure_ascii=False, separators=(",", ":"))
    )
