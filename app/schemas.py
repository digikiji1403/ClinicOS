from datetime import date, time
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _validate_bounded_json(value: Any) -> Any:
    """Keep untrusted nested tool payloads small and shallow before tool validation."""
    try:
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ValueError("Arguments must contain JSON-compatible values.") from exc
    if len(encoded) > 8192:
        raise ValueError("Arguments must not exceed 8 KB.")
    if isinstance(value, dict) and len(value) > 20:
        raise ValueError("Arguments may contain at most 20 fields.")
    if isinstance(value, list) and len(value) > 50:
        raise ValueError("Argument lists may contain at most 50 items.")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or len(key) > 100:
                raise ValueError("Argument keys must be strings of at most 100 characters.")
            _validate_nested_value(item, depth=1)
    elif isinstance(value, list):
        for item in value:
            _validate_nested_value(item, depth=1)
    return value


def _validate_nested_value(value: Any, depth: int) -> None:
    if depth > 4:
        raise ValueError("Argument nesting must not exceed four levels.")
    if isinstance(value, str) and len(value) > 1000:
        raise ValueError("Argument strings must not exceed 1,000 characters.")
    if isinstance(value, dict):
        if len(value) > 20:
            raise ValueError("Nested objects may contain at most 20 fields.")
        for key, item in value.items():
            if not isinstance(key, str) or len(key) > 100:
                raise ValueError("Argument keys must be strings of at most 100 characters.")
            _validate_nested_value(item, depth + 1)
    elif isinstance(value, list):
        if len(value) > 50:
            raise ValueError("Nested lists may contain at most 50 items.")
        for item in value:
            _validate_nested_value(item, depth + 1)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class CreateAppointmentArgs(StrictModel):
    patient_name: str = Field(min_length=1, max_length=100)
    doctor_name: str = Field(min_length=1, max_length=100)
    appointment_date: date
    appointment_time: time


class RescheduleAppointmentArgs(StrictModel):
    appointment_id: int = Field(gt=0)
    new_date: date
    new_time: time


class CancelAppointmentArgs(StrictModel):
    appointment_id: int = Field(gt=0)


class ListAppointmentsArgs(StrictModel):
    appointment_date: date | None = None
    patient_name: str | None = Field(default=None, max_length=100)
    doctor_name: str | None = Field(default=None, max_length=100)
    upcoming_only: bool = False
    limit: int | None = Field(default=None, ge=1, le=100)


class CheckAvailabilityArgs(StrictModel):
    doctor_name: str = Field(min_length=1, max_length=100)
    appointment_date: date
    appointment_time: time | None = None


class FindPatientArgs(StrictModel):
    name: str = Field(min_length=1, max_length=100)


ToolName = Literal[
    "create_appointment",
    "reschedule_appointment",
    "cancel_appointment",
    "list_appointments",
    "check_doctor_availability",
    "find_patient",
]


class ToolExecutionRequest(StrictModel):
    tool: ToolName
    arguments: dict[str, Any] = Field(max_length=20)
    confirmation_token: str | None = Field(default=None, max_length=256)

    @field_validator("arguments")
    @classmethod
    def arguments_are_bounded(cls, value):
        return _validate_bounded_json(value)


class AgentProposal(StrictModel):
    intent: str = Field(min_length=1, max_length=120)
    tool: ToolName | None = None
    arguments: dict[str, Any] = Field(default_factory=dict, max_length=20)
    requires_clarification: bool = False
    clarification_question: str | None = Field(default=None, max_length=500)
    requires_confirmation: bool = False
    reason: str | None = Field(default=None, max_length=500)

    @field_validator("arguments")
    @classmethod
    def arguments_are_bounded(cls, value):
        return _validate_bounded_json(value)


class ToolExecutionResponse(StrictModel):
    status: Literal["success", "confirmation_required", "error"]
    tool: str
    result: Any | None = None
    message: str | None = None
    confirmation_token: str | None = None


class AgentMessageRequest(StrictModel):
    message: str = Field(min_length=1, max_length=4000)
