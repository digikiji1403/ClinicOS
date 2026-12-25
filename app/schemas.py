from datetime import date, time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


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
    arguments: dict[str, Any]
    confirmation_token: str | None = None


class AgentProposal(StrictModel):
    intent: str
    tool: ToolName | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    requires_clarification: bool = False
    clarification_question: str | None = None
    requires_confirmation: bool = False
    reason: str | None = None


class ToolExecutionResponse(StrictModel):
    status: Literal["success", "confirmation_required", "error"]
    tool: str
    result: Any | None = None
    message: str | None = None
    confirmation_token: str | None = None


class AgentMessageRequest(StrictModel):
    message: str = Field(min_length=1, max_length=4000)
