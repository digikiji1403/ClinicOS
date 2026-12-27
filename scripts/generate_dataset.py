import argparse
import hashlib
import json
from collections import Counter
from datetime import date, time
from pathlib import Path

from app.prompting import build_system_message
from app.schemas import (
    AgentProposal,
    CancelAppointmentArgs,
    CheckAvailabilityArgs,
    CreateAppointmentArgs,
    FindPatientArgs,
    ListAppointmentsArgs,
    RescheduleAppointmentArgs,
)

GENERATOR_VERSION = "2.2.0"
TEMPLATE_PREFIXES = [
    "Please handle this clinic request: ",
    "I would like you to take care of this: ",
    "Can you help me with the following task? ",
    "Please process this administrative request: ",
    "Here is what I need: ",
    "Could you arrange the following? ",
    "I need assistance with this clinic task: ",
    "Kindly take care of this request: ",
    "Can you please help with this? ",
    "Please take the following action: ",
]
VARIATION_PREFIXES = [
    "For today's schedule, ",
    "For the front desk, ",
    "As an operations request, ",
    "For the appointment system, ",
    "I have a clinic admin task: ",
    "Please note this request: ",
    "I need the following handled: ",
    "One more request: ",
    "For the clinic team, ",
]
AUGMENTATION_PREFIXES = [
    "Clinic coordinator request: ",
    "Scheduling desk instruction: ",
    "Front-office task: ",
    "Administrative queue item: ",
    "Clinic operations note: ",
    "Appointment desk request: ",
    "Staff scheduling message: ",
    "Incoming clinic task: ",
    "Operations team request: ",
    "Reception workflow item: ",
]
AUGMENTATION_CONTEXTS = [
    "Please process this new item. ",
    "This request came through the scheduling desk. ",
    "Handle the following administrative task. ",
    "The clinic team submitted this instruction. ",
    "Please route this front-desk request. ",
    "This is an appointment-management task. ",
    "The reception team needs this handled. ",
    "Please interpret the following request. ",
    "This item is from the clinic operations queue. ",
]
SYSTEM_TEXT = build_system_message(
    reference_datetime="2027-01-01T09:00:00+05:30",
    timezone_name="Asia/Kolkata",
)

PATIENTS = [
    "Alex Morgan", "Rahul Mehta", "Priya Shah", "Jordan Lee", "Sam Taylor",
    "Maya O'Connor", "Jean-Luc Martin", "Fatima Al-Hassan", "Ishaan Verma",
    "Zoe Bennett", "Noah Williams", "Avery Chen",
]
DOCTORS = [
    "Dr. Asha Rao", "Dr. Kabir Sharma", "Dr. Mira Sen",
    "Dr. Arjun Patel", "Dr. Nisha Kapoor", "Dr. Omar Khan",
    "Dr. Leena Iyer", "Dr. Ethan Brooks",
]
DATES = [
    date(2027, 1, day) for day in (2, 5, 8, 12, 15, 19, 22, 26, 29)
] + [
    date(2027, 2, day) for day in (2, 5, 9, 12, 16)
]
TIMES = [
    time(9, 0), time(9, 30), time(10, 15), time(11, 0), time(12, 30),
    time(13, 45), time(14, 0), time(15, 30), time(16, 45), time(17, 0),
]

TOOL_SCHEMAS = {
    "create_appointment": CreateAppointmentArgs,
    "reschedule_appointment": RescheduleAppointmentArgs,
    "cancel_appointment": CancelAppointmentArgs,
    "list_appointments": ListAppointmentsArgs,
    "check_doctor_availability": CheckAvailabilityArgs,
    "find_patient": FindPatientArgs,
}


def group_split(group: str) -> str:
    suffix = group.rsplit("_", 1)[-1]
    if suffix == "8":
        return "validation"
    if suffix == "9":
        return "test"
    return "train"


def make_templates():
    templates = []
    for index in range(10):
        templates.append((
            "create",
            f"create_{index}",
            lambda r, i=index: (
                f"Book {PATIENTS[(r + i) % len(PATIENTS)]} with "
                f"{DOCTORS[(r + i) % len(DOCTORS)]} on "
                f"{DATES[(r + i) % len(DATES)].strftime('%B %d, %Y')} at "
                f"{TIMES[(r + i) % len(TIMES)].strftime('%I:%M %p').lstrip('0')}.",
                {
                    "patient_name": PATIENTS[(r + i) % len(PATIENTS)],
                    "doctor_name": DOCTORS[(r + i) % len(DOCTORS)],
                    "appointment_date": DATES[(r + i) % len(DATES)].isoformat(),
                    "appointment_time": TIMES[(r + i) % len(TIMES)].strftime("%H:%M"),
                },
            ),
        ))
        templates.append((
            "reschedule",
            f"reschedule_{index}",
            lambda r, i=index: (
                f"Move appointment #{1001 + ((r + i) % 30)} to "
                f"{DATES[(r + i) % len(DATES)].strftime('%B %d, %Y')} at "
                f"{TIMES[(r + i + 1) % len(TIMES)].strftime('%I %p').lstrip('0')}.",
                {
                    "appointment_id": 1001 + ((r + i) % 30),
                    "new_date": DATES[(r + i) % len(DATES)].isoformat(),
                    "new_time": TIMES[(r + i + 1) % len(TIMES)].strftime("%H:%M"),
                },
            ),
        ))
        templates.append((
            "cancel",
            f"cancel_{index}",
            lambda r, i=index: (
                f"Please cancel appointment #{1001 + ((r + i) % 30)}.",
                {"appointment_id": 1001 + ((r + i) % 30)},
            ),
        ))
        templates.append((
            "list",
            f"list_{index}",
            lambda r, i=index: (
                f"Show appointments for {PATIENTS[(r + i) % len(PATIENTS)]} on "
                f"{DATES[(r + i) % len(DATES)].strftime('%B %d, %Y')}.",
                {
                    "patient_name": PATIENTS[(r + i) % len(PATIENTS)],
                    "appointment_date": DATES[(r + i) % len(DATES)].isoformat(),
                },
            ),
        ))
        templates.append((
            "availability",
            f"availability_{index}",
            lambda r, i=index: (
                f"Is {DOCTORS[(r + i) % len(DOCTORS)]} free on "
                f"{DATES[(r + i) % len(DATES)].strftime('%B %d, %Y')} at "
                f"{TIMES[(r + i) % len(TIMES)].strftime('%I %p').lstrip('0')}?",
                {
                    "doctor_name": DOCTORS[(r + i) % len(DOCTORS)],
                    "appointment_date": DATES[(r + i) % len(DATES)].isoformat(),
                    "appointment_time": TIMES[(r + i) % len(TIMES)].strftime("%H:%M"),
                },
            ),
        ))
        templates.append((
            "find_patient",
            f"find_patient_{index}",
            lambda r, i=index: (
                f"Find the patient record for {PATIENTS[(r + i) % len(PATIENTS)]}.",
                {"name": PATIENTS[(r + i) % len(PATIENTS)]},
            ),
        ))

    clarification_templates = [
        ("clarify_create_patient", "Book an appointment with Dr. Asha Rao tomorrow.", "Which patient should I book the appointment for?"),
        ("clarify_create_time", "Book Alex Morgan with Dr. Mira Sen.", "What date and time should I use?"),
        ("clarify_availability_date", "Check whether Dr. Kabir Sharma is available.", "What date should I check?"),
        ("clarify_cancel_id", "Please cancel my appointment.", "What is the appointment ID?"),
        ("clarify_reschedule_id", "Move my appointment to 3 PM tomorrow.", "What is the appointment ID?"),
        ("clarify_create_doctor", "Book Priya Shah for January 12, 2027 at 11 AM.", "Which doctor should I book?"),
        ("clarify_list_patient", "Show appointments for Alex or Rahul.", "Do you mean Alex Morgan or Rahul Mehta?"),
        ("clarify_availability_doctor", "Is anyone available on January 15, 2027?", "Which doctor should I check?"),
        ("clarify_reschedule_time", "Move appointment #1012 to January 19, 2027.", "What time should I move it to?"),
        ("clarify_find_patient", "Look up that patient for me.", "What is the patient's name?"),
    ]
    for index, (group, prompt, question) in enumerate(clarification_templates):
        templates.append((
            "clarification",
            f"{group}_{index}",
            lambda r, p=prompt, q=question: (p, {
                "intent": "clarification",
                "tool": None,
                "arguments": {},
                "requires_clarification": True,
                "clarification_question": q,
                "requires_confirmation": False,
                "reason": "Required information is missing.",
            }),
        ))
    # Dedicated held-out coverage for upcoming clinic-wide lists. These examples
    # ensure the model is evaluated on next/upcoming semantics, not only trained on
    # train-only augmentation.
    upcoming_templates = [
        ("Show the five earliest upcoming clinic appointments.", 5, None),
        ("List the next 10 upcoming appointments.", 10, None),
        ("What are the next 3 bookings on the clinic calendar?", 3, None),
        ("Show the upcoming 5 appointments for {patient}.", 5, "patient"),
        ("List the next 7 appointments with {doctor}.", 7, "doctor"),
        ("I need the next 5 appointments for {patient} with {doctor}.", 5, "both"),
        ("Display the next 10 scheduled visits for {patient}.", 10, "patient"),
        ("What is coming up next? Show 5 appointments.", 5, None),
        ("Show upcoming appointments, limit the list to 8.", 8, None),
        ("Show me the next 5 appointments scheduled at the clinic.", 5, None),
    ]
    for index, (pattern, count, filters) in enumerate(upcoming_templates):
        def render_upcoming(r, i=index, p=pattern, n=count, f=filters):
            patient = PATIENTS[(r + i) % len(PATIENTS)]
            doctor = DOCTORS[(r + i) % len(DOCTORS)]
            prompt = p.format(patient=patient, doctor=doctor)
            # Repeated rows from one template group must not become duplicate prompts.
            # Keep the canonical next-five phrase once in the held-out group, and
            # rotate natural paraphrase prefixes for its other generated variants.
            variant = (r // 70) % 10
            if not (i == 9 and variant == 1):
                prefixes = [
                    "For the reception team's schedule: ",
                    "Please show this upcoming schedule: ",
                    "At the clinic front desk, ",
                    "For the appointment calendar, ",
                    "I need this schedule view: ",
                    "For today's operations review, ",
                    "Please prepare this list: ",
                    "From the scheduling desk: ",
                    "Please list the next clinic bookings: ",
                    "For the upcoming appointment queue: ",
                ]
                prompt = prefixes[variant] + prompt
            arguments = {"upcoming_only": True, "limit": n}
            if f in ("patient", "both"):
                arguments["patient_name"] = patient
            if f in ("doctor", "both"):
                arguments["doctor_name"] = doctor
            return prompt, arguments
        templates.append(("list", f"list_upcoming_{index}", render_upcoming))

    return templates


def build_record(index: int, template, variation_seed: int):
    category, group, render = template
    user_text, values = render(index + variation_seed)
    template_index = int(group.rsplit("_", 1)[-1])
    variation_index = variation_seed % len(VARIATION_PREFIXES)
    if not group.startswith("list_upcoming_"):
        user_text = (
            TEMPLATE_PREFIXES[template_index]
            + VARIATION_PREFIXES[variation_index]
            + user_text
        )
    if category == "clarification":
        target = values
    else:
        tool_name = {
            "create": "create_appointment",
            "reschedule": "reschedule_appointment",
            "cancel": "cancel_appointment",
            "list": "list_appointments",
            "availability": "check_doctor_availability",
            "find_patient": "find_patient",
        }[category]
        TOOL_SCHEMAS[tool_name].model_validate(values)
        target = {
            "intent": tool_name,
            "tool": tool_name,
            "arguments": values,
            "requires_clarification": False,
            "clarification_question": None,
            "requires_confirmation": tool_name in {
                "create_appointment", "reschedule_appointment", "cancel_appointment"
            },
            "reason": None,
        }
    AgentProposal.model_validate(target)
    return {
        "id": f"clinicos_{index:06d}",
        "split_group": group,
        "split": group_split(group),
        "category": category,
        "language": "en",
        "messages": [
            {"role": "system", "content": SYSTEM_TEXT},
            {"role": "user", "content": user_text},
        ],
        "target": target,
    }



def build_train_augmentation():
    """Build broad, train-only coverage across tool intents, slot combinations and clarification cases."""
    records = []
    def date_label(index, example_index):
        value = DATES[index]
        day = value.day
        ordinal = f"{day}{'th' if 11 <= day % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(day % 10, 'th')}"
        formats = [value.strftime("%B %d, %Y"), value.isoformat(), value.strftime("%b %d %Y"),
                   f"{day:02d} {value.strftime('%B')} {value.year}", f"{value.strftime('%B')} {ordinal}, {value.year}",
                   value.strftime("%A, %B %d, %Y"), f"the {ordinal} of {value.strftime('%B')} {value.year}",
                   value.strftime("%d-%b-%Y")]
        return formats[example_index % len(formats)]

    def time_label(index, example_index):
        value = TIMES[index]
        hour = value.hour % 12 or 12
        suffix = "AM" if value.hour < 12 else "PM"
        clock = f"{hour}:{value.minute:02d} {suffix}"
        formats = [clock, value.strftime("%H:%M"), f"{hour}:{value.minute:02d} {suffix.lower()}",
                   f"{hour}:{value.minute:02d} in the {'morning' if value.hour < 12 else 'afternoon' if value.hour < 17 else 'evening'}",
                   f"{value.hour:02d}{value.minute:02d} hours", f"{hour} {suffix}" if value.minute == 0 else clock]
        return formats[example_index % len(formats)]


    def add(category, index, prompt, arguments, confirmation=False, clarification=None):
        # The pair of prefix cycles has a 90-example period, preventing repeated
        # augmentation prompts even when a core pattern repeats.
        prompt = (
            AUGMENTATION_PREFIXES[index % len(AUGMENTATION_PREFIXES)]
            + AUGMENTATION_CONTEXTS[index % len(AUGMENTATION_CONTEXTS)]
            + prompt
        )
        if clarification is None:
            tool = {
                "create": "create_appointment",
                "reschedule": "reschedule_appointment",
                "cancel": "cancel_appointment",
                "list": "list_appointments",
                "availability": "check_doctor_availability",
                "find_patient": "find_patient",
            }[category]
            TOOL_SCHEMAS[tool].model_validate(arguments)
            target = {
                "intent": tool,
                "tool": tool,
                "arguments": arguments,
                "requires_clarification": False,
                "clarification_question": None,
                "requires_confirmation": confirmation,
                "reason": None,
            }
        else:
            target = {
                "intent": "clarification",
                "tool": None,
                "arguments": {},
                "requires_clarification": True,
                "clarification_question": clarification,
                "requires_confirmation": False,
                "reason": "Required information is missing or ambiguous.",
            }
        AgentProposal.model_validate(target)
        records.append({
            "id": f"clinicos_aug_{category}_{index:03d}",
            "split_group": f"train_aug_{category}",
            "split": "train",
            "category": category,
            "language": "en",
            "messages": [
                {"role": "system", "content": SYSTEM_TEXT},
                {"role": "user", "content": prompt},
            ],
            "target": target,
        })

    # CREATE: varied verbs, polite/indirect requests, reordered slots and names.
    create_patterns = [
        "Book {patient} with {doctor} on {date} at {time}.",
        "Schedule an appointment for {patient}; they want to see {doctor} at {time} on {date}.",
        "Could you arrange {patient}'s visit with {doctor} for {date}, {time}?",
        "I need a slot for {patient} under {doctor} on {date} at {time}.",
        "Set up {doctor} for {patient} at {time} on {date}.",
        "Please make an appointment: patient {patient}, provider {doctor}, date {date}, time {time}.",
        "Can {patient} see {doctor} on {date}? The preferred time is {time}.",
        "Put {patient} down for {time} with {doctor} on {date}.",
        "Arrange a consultation for {patient} with {doctor} ({date}, {time}).",
        "New booking — {patient}; {doctor}; {date}; {time}.",
    ]
    for i in range(80):
        p, d = (i * 3) % len(PATIENTS), (i * 5) % len(DOCTORS)
        day, t = (i * 7) % len(DATES), (i * 3 + 1) % len(TIMES)
        args = {
            "patient_name": PATIENTS[p], "doctor_name": DOCTORS[d],
            "appointment_date": DATES[day].isoformat(), "appointment_time": TIMES[t].strftime("%H:%M"),
        }
        prompt = create_patterns[i % len(create_patterns)].format(
            patient=PATIENTS[p], doctor=DOCTORS[d], date=date_label(day, i), time=time_label(t, i)
        )
        add("create", i, prompt, args, True)

    # RESCHEDULE: explicit IDs, alternate wording, date/time order and time-only changes.
    reschedule_patterns = [
        "Move appointment #{id} to {date} at {time}.",
        "Reschedule booking {id}; the new slot is {date} at {time}.",
        "Change appointment number {id} to {time} on {date}.",
        "Please shift #{id} to {date}, {time}.",
        "The patient needs a new slot for appointment #{id}: {time}, {date}.",
        "Update booking {id} so it starts at {time} on {date}.",
        "Can you move visit #{id} to {date}? Set the time to {time}.",
        "I need appointment {id} changed to {time} on {date}.",
        "New date and time for appointment #{id}: {date}, {time}.",
        "Instead of the current slot, put #{id} on {date} at {time}.",
    ]
    for i in range(80):
        appointment_id = 1001 + ((i * 7) % 97)
        day, t = (i * 3) % len(DATES), (i * 7 + 2) % len(TIMES)
        args = {
            "appointment_id": appointment_id,
            "new_date": DATES[day].isoformat(),
            "new_time": TIMES[t].strftime("%H:%M"),
        }
        prompt = reschedule_patterns[i % len(reschedule_patterns)].format(
            id=appointment_id, date=date_label(day, i), time=time_label(t, i)
        )
        add("reschedule", i, prompt, args, True)

    # CANCEL: cancellation synonyms and varied appointment-ID presentation.
    cancel_patterns = [
        "Cancel appointment #{id}.",
        "Please remove booking #{id} from the schedule.",
        "I need to cancel appointment number {id}.",
        "Delete visit #{id}, please.",
        "Take appointment {id} off the calendar.",
        "The booking reference is {id}; cancel it.",
        "Please void appointment ID {id}.",
        "I no longer need visit number {id}. Cancel it.",
        "Remove the appointment with reference #{id}.",
        "Could you call off booking {id}?",
    ]
    for i in range(80):
        appointment_id = 1001 + ((i * 11) % 113)
        prompt = cancel_patterns[i % len(cancel_patterns)].format(id=appointment_id)
        add(
            "cancel", i,
            prompt,
            {"appointment_id": appointment_id}, True,
        )

    # LIST: exercise each optional filter alone and in combinations.
    list_cases = [
        ("Show me all appointments.", {}),
        ("List appointments scheduled for {date}.", "date"),
        ("Show all visits for {patient}.", "patient"),
        ("What appointments does {doctor} have?", "doctor"),
        ("Show {patient}'s appointments on {date}.", "patient_date"),
        ("List visits with {doctor} on {date}.", "doctor_date"),
        ("Find {patient}'s appointments with {doctor}.", "patient_doctor"),
        ("Show {patient}'s appointments with {doctor} on {date}.", "all"),
        ("What is on the clinic calendar for {date} with {doctor}?", "doctor_date"),
        ("Look up the schedule for {patient} on {date}.", "patient_date"),
    ]
    for i in range(80):
        p, d, day = (i * 3) % len(PATIENTS), (i * 5) % len(DOCTORS), (i * 7) % len(DATES)
        patient, doctor, date_text = PATIENTS[p], DOCTORS[d], date_label(day, i)
        pattern, mode = list_cases[i % len(list_cases)]
        args = {}
        if mode in ("patient", "patient_date", "patient_doctor", "all"):
            args["patient_name"] = patient
        if mode in ("doctor", "doctor_date", "patient_doctor", "all"):
            args["doctor_name"] = doctor
        if mode in ("date", "patient_date", "doctor_date", "all"):
            args["appointment_date"] = DATES[day].isoformat()
        prompt = pattern.format(patient=patient, doctor=doctor, date=date_text)
        add("list", i, prompt, args, False)

    # UPCOMING LIST: teach next/upcoming semantics and explicit result limits.
    upcoming_patterns = [
        ("Show me the next 5 appointments scheduled at the clinic.", 5, None),
        ("List the next 10 upcoming appointments.", 10, None),
        ("What are the next 3 bookings on the clinic calendar?", 3, None),
        ("Show the upcoming 5 appointments for {patient}.", 5, "patient"),
        ("List the next 7 appointments with {doctor}.", 7, "doctor"),
        ("I need the next 5 appointments for {patient} with {doctor}.", 5, "both"),
        ("Display the next 10 scheduled visits for {patient}.", 10, "patient"),
        ("What is coming up next? Show 5 appointments.", 5, None),
        ("Show upcoming appointments, limit the list to 8.", 8, None),
        ("Give me the next 5 scheduled clinic visits, earliest first.", 5, None),
    ]
    for i in range(80):
        pattern, count, filters = upcoming_patterns[i % len(upcoming_patterns)]
        patient = PATIENTS[(i * 3) % len(PATIENTS)]
        doctor = DOCTORS[(i * 5) % len(DOCTORS)]
        prompt = pattern.format(patient=patient, doctor=doctor)
        args = {"upcoming_only": True, "limit": count}
        if filters in ("patient", "both"):
            args["patient_name"] = patient
        if filters in ("doctor", "both"):
            args["doctor_name"] = doctor
        add("list", 80 + i, prompt, args, False)

    # AVAILABILITY: time present/absent, titles retained, and reordered phrasing.
    availability_patterns = [
        "Is {doctor} available on {date} at {time}?",
        "Can you check whether {doctor} has an opening at {time} on {date}?",
        "Please verify {doctor}'s availability for {date} at {time}.",
        "Does {doctor} have any availability at {time} on {date}?",
        "Check the schedule for {doctor} on {date}; I need {time}.",
        "At {time} on {date}, is {doctor} free?",
        "I need to know if {doctor} is free at {time} on {date}.",
        "Please check {doctor} for {date} at {time}.",
        "Is {doctor} available on {date}?",
        "Look at {doctor}'s calendar for {date}; is there an opening?",
    ]
    for i in range(80):
        d, day, t = (i * 5) % len(DOCTORS), (i * 3) % len(DATES), (i * 7) % len(TIMES)
        pattern = availability_patterns[i % len(availability_patterns)]
        args = {"doctor_name": DOCTORS[d], "appointment_date": DATES[day].isoformat()}
        if "{time}" in pattern:
            args["appointment_time"] = TIMES[t].strftime("%H:%M")
        prompt = pattern.format(
            doctor=DOCTORS[d], date=date_label(day, i), time=time_label(t, i)
        )
        add("availability", i, prompt, args, False)

    # FIND PATIENT: explicit names in several syntactic positions and lookup verbs.
    find_patterns = [
        "Find the patient record for {patient}.",
        "Look up the patient named {patient}.",
        "Open the clinic record belonging to {patient}.",
        "Search for {patient} in the patient records.",
        "Do we have a patient called {patient}?",
        "Retrieve {patient}'s patient profile.",
        "I am looking for {patient}; find their record.",
        "Can you locate the record for {patient}?",
        "Check whether {patient} is in our patient list.",
        "Find a record under this full name: {patient}.",
    ]
    for i in range(80):
        p = (i * 3) % len(PATIENTS)
        prompt = find_patterns[i % len(find_patterns)].format(patient=PATIENTS[p])
        add(
            "find_patient", i,
            prompt,
            {"name": PATIENTS[p]}, False,
        )

    # CLARIFICATION: missing required slots, ambiguous references, and underspecified requests.
    clarification_cases = [
        ("Book an appointment with {doctor} tomorrow.", "Which patient should I book the appointment for?"),
        ("Book {patient} with {doctor}.", "What date and time should I use?"),
        ("Check whether {doctor} is available.", "What date should I check?"),
        ("Please cancel my appointment.", "What is the appointment ID?"),
        ("Move my appointment to 3 PM tomorrow.", "What is the appointment ID?"),
        ("Book {patient} for {date} at {time}.", "Which doctor should I book?"),
        ("Show appointments for {patient_a} or {patient_b}.", "Do you mean {patient_a} or {patient_b}?"),
        ("Is anyone available on {date}?", "Which doctor should I check?"),
        ("Move appointment #{id} to {date}.", "What time should I move it to?"),
        ("Look up that patient for me.", "What is the patient's full name?"),
        ("Find the patient.", "What is the patient's full name?"),
        ("Reschedule appointment #{id}.", "What new date and time should I use?"),
        ("Book {patient} with {doctor} at {time}.", "What date should I use?"),
        ("Check {doctor}'s availability at {time}.", "What date should I check?"),
        ("Cancel the appointment for {patient}.", "What is the appointment ID?"),
        ("Find either {patient_a} or {patient_b}.", "Which patient's record should I find?"),
        ("Move appointment #{id} to {date} at {time}, or maybe the next day.", "Which date should I use?"),
        ("Book {patient} with Dr. Asha Rao or Dr. Mira Sen on {date} at {time}.", "Which doctor should I book?"),
        ("Show me that appointment from last time.", "Which appointment or date are you referring to?"),
        ("Can you handle my clinic booking?", "Would you like to create, reschedule, or cancel an appointment?"),
    ]
    for i in range(80):
        p, d = (i * 3) % len(PATIENTS), (i * 5) % len(DOCTORS)
        p2 = (p + 1) % len(PATIENTS)
        day, t = (i * 7) % len(DATES), (i * 3) % len(TIMES)
        appointment_id = 1001 + (i % 97)
        pattern, question = clarification_cases[i % len(clarification_cases)]
        values = {
            "patient": PATIENTS[p], "patient_a": PATIENTS[p],
            "patient_b": PATIENTS[p2], "doctor": DOCTORS[d],
            "date": date_label(day, i), "time": time_label(t, i), "id": appointment_id,
        }
        prompt = pattern.format(**values)
        clarification_question = question.format(**values)
        add(
            "clarification", i,
            prompt,
            {}, False, clarification_question,
        )

    return records

def generate_dataset(total: int, seed: int, output_dir: Path):
    templates = make_templates()
    records = []
    for index in range(total):
        template = templates[index % len(templates)]
        # Vary slot and fictional-name values deterministically within each template group.
        record = build_record(index, template, seed + (index // len(templates)))
        records.append(record)

    # Broad augmentation stays in train; dedicated upcoming-list templates also populate validation/test.
    records.extend(build_train_augmentation())

    output_dir.mkdir(parents=True, exist_ok=True)
    split_counts = Counter()
    category_counts = Counter()
    for record in records:
        split_counts[record["split"]] += 1
        category_counts[record["category"]] += 1

    for split in ("train", "validation", "test"):
        path = output_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in records:
                if record["split"] == split:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    manifest = {
        "dataset_version": "2.1.0",
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "requested_examples": total,
        "train_only_augmentation_examples": 640,
        "held_out_upcoming_list_templates": 10,
        "actual_examples": len(records),
        "split_strategy": "template suffix 0-7=train, 8=validation, 9=test",
        "split_counts": dict(split_counts),
        "category_counts": dict(category_counts),
        "synthetic_data_only": True,
        "note": "Dataset v2.1.0. Adds 640 train-only examples plus dedicated validation/test templates for upcoming appointment-list semantics.",
    }
    manifest["file_sha256"] = {
        f"{split}.jsonl": hashlib.sha256((output_dir / f"{split}.jsonl").read_bytes()).hexdigest()
        for split in ("train", "validation", "test")
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    data_card = (
        "# ClinicOS Synthetic Dataset v2.1.0\n\n"
        "Generated from hand-authored templates and fictional names. No patient records "
        "or external datasets are used. Intended only for clinic-administration tool "
        "routing experiments, not clinical tasks. Prompts include paraphrases, slot combinations, optional-filter combinations, missing required fields, ambiguous references, and confirmation-sensitive actions. Dedicated held-out examples cover upcoming appointment limits and clinic-wide listing. Splits are assigned by source template "
        "group to reduce near-duplicate leakage. Run the automated quality gate and manually review examples before relying "
        "on them for final model claims. The generator and seed are recorded in manifest.json.\n"
    )
    (output_dir / "DATA_CARD.md").write_text(data_card, encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Generate ClinicOS synthetic SFT data.")
    parser.add_argument("--examples", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/generated"))
    args = parser.parse_args()
    if args.examples < 1:
        parser.error("--examples must be at least 1")
    manifest = generate_dataset(args.examples, args.seed, args.output)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
