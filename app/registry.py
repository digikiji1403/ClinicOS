from app.schemas import (
    CancelAppointmentArgs,
    CheckAvailabilityArgs,
    CreateAppointmentArgs,
    FindPatientArgs,
    ListAppointmentsArgs,
    RescheduleAppointmentArgs,
)
from app.tools import (
    cancel_appointment,
    check_doctor_availability,
    create_appointment,
    find_patient,
    list_appointments,
    reschedule_appointment,
)

# This registry is the backend's source of truth for callable tools.
# The model may suggest a tool name; it cannot add or redefine tools.
TOOL_CONFIG = {
    "create_appointment": (CreateAppointmentArgs, create_appointment, True),
    "reschedule_appointment": (RescheduleAppointmentArgs, reschedule_appointment, True),
    "cancel_appointment": (CancelAppointmentArgs, cancel_appointment, True),
    "list_appointments": (ListAppointmentsArgs, list_appointments, False),
    "check_doctor_availability": (CheckAvailabilityArgs, check_doctor_availability, False),
    "find_patient": (FindPatientArgs, find_patient, False),
}
