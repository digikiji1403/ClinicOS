import argparse
import json
from collections import Counter
from datetime import date, time
from pathlib import Path

from app.schemas import (
    AgentProposal,
    CancelAppointmentArgs,
    CheckAvailabilityArgs,
    CreateAppointmentArgs,
    FindPatientArgs,
    ListAppointmentsArgs,
    RescheduleAppointmentArgs,
)

GENERATOR_VERSION = "0.2.0"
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
SYSTEM_TEXT = (
    "You are the ClinicOS routing model. Return only the required JSON object. "
    "Do not invent missing values."
)

PATIENTS = ["Alex Morgan", "Rahul Mehta", "Priya Shah", "Jordan Lee", "Sam Taylor"]
DOCTORS = ["Dr. Asha Rao", "Dr. Kabir Sharma", "Dr. Mira Sen"]
DATES = [date(2027, 1, day) for day in (5, 8, 12, 15, 19, 22, 26)]
TIMES = [time(hour=h) for h in (9, 10, 11, 13, 14, 15, 16)]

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
                f"{TIMES[(r + i) % len(TIMES)].strftime('%I %p').lstrip('0')}.",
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
    return templates


def build_record(index: int, template, variation_seed: int):
    category, group, render = template
    user_text, values = render(index + variation_seed)
    template_index = int(group.rsplit("_", 1)[-1])
    variation_index = variation_seed % len(VARIATION_PREFIXES)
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
    """Add targeted synthetic examples to train without changing validation/test."""
    records = []
    date_labels = [value.strftime("%B %d, %Y") for value in DATES]
    time_labels = [value.strftime("%I %p").lstrip("0") for value in TIMES]
    availability_patterns = [
        "Is {doctor} available on {date} at {time}?",
        "Can you check whether {doctor} has an opening at {time} on {date}?",
        "Please verify {doctor}'s availability for {date} at {time}.",
        "Does {doctor} have any availability at {time} on {date}?",
        "Check the schedule for {doctor} on {date}; I need {time}.",
    ]
    for i in range(30):
        d, day, t = i % 3, (i * 2) % 7, (i * 3) % 7
        arguments = {
            "doctor_name": DOCTORS[d],
            "appointment_date": DATES[day].isoformat(),
            "appointment_time": TIMES[t].strftime("%H:%M"),
        }
        target = {
            "intent": "check_doctor_availability",
            "tool": "check_doctor_availability",
            "arguments": arguments,
            "requires_clarification": False,
            "clarification_question": None,
            "requires_confirmation": False,
            "reason": None,
        }
        AgentProposal.model_validate(target)
        prompt = availability_patterns[i % 5].format(
            doctor=DOCTORS[d], date=date_labels[day], time=time_labels[t]
        )
        records.append({
            "id": f"clinicos_aug_availability_{i:03d}",
            "split_group": "train_aug_availability",
            "split": "train",
            "category": "availability",
            "language": "en",
            "messages": [
                {"role": "system", "content": SYSTEM_TEXT},
                {"role": "user", "content": prompt},
            ],
            "target": target,
        })

    vague_prompts = [
        "Find the patient record I mentioned earlier.",
        "Look up the patient, but I have not provided a name.",
        "I need to locate a patient in the system.",
        "Can you search for that patient?",
        "Please find the patient whose details we discussed.",
        "Open the record for the patient I referred to.",
        "Search the clinic records for the patient I mean.",
        "I need a patient's file, but I cannot recall their name.",
        "Could you identify which patient record I am referring to?",
        "Look up my patient without a name to search by.",
        "Find that person's clinic record for me.",
        "I want to retrieve a patient record; the name is missing.",
        "Search for the patient from my previous request.",
        "Can you pull up the record for that patient?",
        "Please locate the patient I am talking about.",
        "I need you to find a patient, but no name is available.",
        "Retrieve the patient's profile from the clinic system.",
        "Could you look up the patient I have in mind?",
        "Find the correct patient record from this vague request.",
        "Search for the patient record without guessing a name.",
        "Please bring up that patient's details.",
        "I need to look up someone in the patient database.",
        "Can you find the patient record I am asking about?",
        "Locate the patient profile; I do not know the full name.",
        "Search for the patient mentioned in the conversation.",
        "Please identify the patient record, but ask me if you need a name.",
        "I need a patient lookup and have not shared identifying details.",
        "Find the patient I mean, rather than guessing their name.",
        "Can you retrieve that patient's file from the system?",
        "Look for the patient record I am referring to here.",
    ]
    for i, prompt in enumerate(vague_prompts):
        target = {
            "intent": "clarification",
            "tool": None,
            "arguments": {},
            "requires_clarification": True,
            "clarification_question": "What is the patient's name?",
            "requires_confirmation": False,
            "reason": "Required information is missing.",
        }
        AgentProposal.model_validate(target)
        records.append({
            "id": f"clinicos_aug_clarification_{i:03d}",
            "split_group": "train_aug_clarification",
            "split": "train",
            "category": "clarification",
            "language": "en",
            "messages": [
                {"role": "system", "content": SYSTEM_TEXT},
                {"role": "user", "content": prompt},
            ],
            "target": target,
        })

    create_patterns = [
        "Schedule {patient} with {doctor} for {date} at {time}.",
        "Please book {patient} for an appointment with {doctor} on {date} at {time}.",
        "Arrange a visit for {patient}; the doctor is {doctor}, on {date} at {time}.",
        "Set up {patient}'s appointment with {doctor} at {time} on {date}.",
    ]
    for i in range(20):
        p, d, day, t = i % 5, (i * 2) % 3, (i * 3) % 7, (i * 4) % 7
        arguments = {
            "patient_name": PATIENTS[p],
            "doctor_name": DOCTORS[d],
            "appointment_date": DATES[day].isoformat(),
            "appointment_time": TIMES[t].strftime("%H:%M"),
        }
        target = {
            "intent": "create_appointment",
            "tool": "create_appointment",
            "arguments": arguments,
            "requires_clarification": False,
            "clarification_question": None,
            "requires_confirmation": True,
            "reason": None,
        }
        AgentProposal.model_validate(target)
        prompt = create_patterns[i % 4].format(
            patient=PATIENTS[p], doctor=DOCTORS[d],
            date=date_labels[day], time=time_labels[t]
        )
        records.append({
            "id": f"clinicos_aug_create_{i:03d}",
            "split_group": "train_aug_create",
            "split": "train",
            "category": "create",
            "language": "en",
            "messages": [
                {"role": "system", "content": SYSTEM_TEXT},
                {"role": "user", "content": prompt},
            ],
            "target": target,
        })
    return records


def generate_dataset(total: int, seed: int, output_dir: Path):
    templates = make_templates()
    records = []
    for index in range(total):
        template = templates[index % len(templates)]
        # Vary slot and fictional-name values deterministically within each template group.
        record = build_record(index, template, seed + (index // len(templates)))
        records.append(record)

    # Targeted additions stay in train; held-out splits remain unchanged.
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
        "dataset_version": "0.2.0",
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "requested_examples": total,
        "train_only_augmentation_examples": 80,
        "actual_examples": len(records),
        "split_strategy": "template suffix 0-7=train, 8=validation, 9=test",
        "split_counts": dict(split_counts),
        "category_counts": dict(category_counts),
        "synthetic_data_only": True,
        "note": "Template-group split plus controlled prompt variants; run quality gate to verify no prompt leakage.",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    data_card = (
        "# ClinicOS Synthetic Dataset v0.2.0\n\n"
        "Generated from hand-authored templates and fictional names. No patient records "
        "or external datasets are used. Intended only for clinic-administration tool "
        "routing experiments, not clinical tasks. Prompts include controlled paraphrase variation. Splits are assigned by source template "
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
