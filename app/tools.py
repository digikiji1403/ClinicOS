from datetime import date, datetime, time, timedelta

from app.database import get_connection
from app.schemas import (
    CancelAppointmentArgs,
    CheckAvailabilityArgs,
    CreateAppointmentArgs,
    FindPatientArgs,
    ListAppointmentsArgs,
    RescheduleAppointmentArgs,
)


class ToolError(Exception):
    pass


def _get_patient(conn, name: str):
    rows = conn.execute(
        "SELECT id, name FROM patients WHERE name = ? COLLATE NOCASE", (name.strip(),)
    ).fetchall()
    if not rows:
        raise ToolError(f"No patient found with the name '{name}'.")
    return rows[0]


def _get_doctor(conn, name: str):
    rows = conn.execute(
        "SELECT id, name FROM doctors WHERE name = ? COLLATE NOCASE", (name.strip(),)
    ).fetchall()
    if not rows:
        raise ToolError(f"No doctor found with the name '{name}'.")
    return rows[0]


def _slot_is_free(conn, doctor_id: int, day: date, slot: time, exclude_id: int | None = None):
    query = """
        SELECT id FROM appointments
        WHERE doctor_id = ? AND appointment_date = ?
          AND appointment_time = ? AND status = 'scheduled'
    """
    params = [doctor_id, day.isoformat(), slot.strftime("%H:%M")]
    if exclude_id is not None:
        query += " AND id != ?"
        params.append(exclude_id)
    return conn.execute(query, params).fetchone() is None


def create_appointment(args: CreateAppointmentArgs):
    if args.appointment_date < date.today():
        raise ToolError("Appointments cannot be created in the past.")
    with get_connection() as conn:
        patient = _get_patient(conn, args.patient_name)
        doctor = _get_doctor(conn, args.doctor_name)
        if not _slot_is_free(conn, doctor["id"], args.appointment_date, args.appointment_time):
            raise ToolError("That doctor already has an appointment at this time.")
        cursor = conn.execute(
            """INSERT INTO appointments
               (patient_id, doctor_id, appointment_date, appointment_time, status)
               VALUES (?, ?, ?, ?, 'scheduled')""",
            (patient["id"], doctor["id"], args.appointment_date.isoformat(),
             args.appointment_time.strftime("%H:%M")),
        )
        return {
            "appointment_id": cursor.lastrowid,
            "patient": patient["name"],
            "doctor": doctor["name"],
            "date": args.appointment_date.isoformat(),
            "time": args.appointment_time.strftime("%H:%M"),
            "status": "scheduled",
        }


def reschedule_appointment(args: RescheduleAppointmentArgs):
    if args.new_date < date.today():
        raise ToolError("Appointments cannot be moved into the past.")
    with get_connection() as conn:
        appointment = conn.execute(
            """SELECT * FROM appointments WHERE id = ? AND status = 'scheduled'""",
            (args.appointment_id,),
        ).fetchone()
        if not appointment:
            raise ToolError("Scheduled appointment not found.")
        if not _slot_is_free(
            conn, appointment["doctor_id"], args.new_date, args.new_time, args.appointment_id
        ):
            raise ToolError("That doctor already has an appointment at the requested time.")
        conn.execute(
            """UPDATE appointments SET appointment_date = ?, appointment_time = ?
               WHERE id = ?""",
            (args.new_date.isoformat(), args.new_time.strftime("%H:%M"), args.appointment_id),
        )
        return {
            "appointment_id": args.appointment_id,
            "date": args.new_date.isoformat(),
            "time": args.new_time.strftime("%H:%M"),
            "status": "scheduled",
        }


def cancel_appointment(args: CancelAppointmentArgs):
    with get_connection() as conn:
        cursor = conn.execute(
            """UPDATE appointments SET status = 'cancelled'
               WHERE id = ? AND status = 'scheduled'""",
            (args.appointment_id,),
        )
        if cursor.rowcount == 0:
            raise ToolError("Scheduled appointment not found.")
        return {"appointment_id": args.appointment_id, "status": "cancelled"}


def list_appointments(args: ListAppointmentsArgs):
    query = """
        SELECT a.id, p.name AS patient, d.name AS doctor, d.specialty,
               a.appointment_date AS date, a.appointment_time AS time, a.status
        FROM appointments a
        JOIN patients p ON p.id = a.patient_id
        JOIN doctors d ON d.id = a.doctor_id
        WHERE 1 = 1
    """
    params = []
    if args.appointment_date:
        query += " AND a.appointment_date = ?"
        params.append(args.appointment_date.isoformat())
    if args.patient_name:
        query += " AND p.name = ? COLLATE NOCASE"
        params.append(args.patient_name.strip())
    if args.doctor_name:
        query += " AND d.name = ? COLLATE NOCASE"
        params.append(args.doctor_name.strip())
    if args.upcoming_only:
        today = date.today().isoformat()
        current_time = datetime.now().strftime("%H:%M")
        query += """ AND a.status = 'scheduled'
                     AND (a.appointment_date > ?
                          OR (a.appointment_date = ? AND a.appointment_time >= ?))"""
        params.extend([today, today, current_time])
    query += " ORDER BY a.appointment_date, a.appointment_time, a.id LIMIT ?"
    # Upcoming requests default to a concise top-10; unrestricted history lists
    # retain the larger safety cap. An explicit user limit always wins.
    params.append(args.limit if args.limit is not None else (10 if args.upcoming_only else 100))
    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]


def check_doctor_availability(args: CheckAvailabilityArgs):
    with get_connection() as conn:
        doctor = _get_doctor(conn, args.doctor_name)
        if args.appointment_time:
            free = _slot_is_free(
                conn, doctor["id"], args.appointment_date, args.appointment_time
            )
            return {
                "doctor": doctor["name"],
                "date": args.appointment_date.isoformat(),
                "time": args.appointment_time.strftime("%H:%M"),
                "available": free,
            }
        booked = {
            row["appointment_time"]
            for row in conn.execute(
                """SELECT appointment_time FROM appointments
                   WHERE doctor_id = ? AND appointment_date = ? AND status = 'scheduled'""",
                (doctor["id"], args.appointment_date.isoformat()),
            ).fetchall()
        }
        slots = [time(hour=h, minute=0).strftime("%H:%M") for h in range(9, 17)]
        return {
            "doctor": doctor["name"],
            "date": args.appointment_date.isoformat(),
            "available_slots": [slot for slot in slots if slot not in booked],
        }


def find_patient(args: FindPatientArgs):
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, name FROM patients WHERE name LIKE ? ORDER BY name LIMIT 20",
            (f"%{args.name.strip()}%",),
        ).fetchall()
        return [dict(row) for row in rows]
