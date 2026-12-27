"""Create a rich, deterministic synthetic clinic workspace for local demos.

Run from the repository root:
    python -m scripts.seed_demo_data

Safe to run repeatedly. The script never contacts external services and never
uses real patient information.
"""
from __future__ import annotations

import argparse
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

from app.database import DB_PATH, get_connection, init_db

SEED_VERSION = "clinic-demo-v1"
FIRST_NAMES = [
    "Avery", "Jordan", "Morgan", "Taylor", "Riley", "Casey", "Cameron", "Parker",
    "Quinn", "Reese", "Rowan", "Skyler", "Emerson", "Finley", "Harper", "Logan",
    "Sage", "Elliot", "Dakota", "Payton", "Alex", "Jamie", "Kendall", "Robin",
    "Sam", "Drew", "Blake", "Charlie", "Devon", "Jules",
]
LAST_NAMES = [
    "Morgan", "Patel", "Shah", "Bennett", "Brooks", "Chen", "Rivera", "Foster",
    "Kapoor", "Reed", "Turner", "Kim", "Mehta", "Parker", "Singh", "Carter",
    "Hayes", "Wong", "Price", "Desai", "Miller", "Ross", "Young", "Ward",
]
DOCTORS = [
    ("Dr. Asha Rao", "General Practice"),
    ("Dr. Kabir Sharma", "Dermatology"),
    ("Dr. Mira Sen", "Cardiology"),
    ("Dr. Ethan Brooks", "Family Medicine"),
    ("Dr. Olivia Chen", "Pediatrics"),
    ("Dr. Noah Patel", "Orthopedics"),
    ("Dr. Sophia Rivera", "Internal Medicine"),
    ("Dr. Liam Foster", "Ophthalmology"),
    ("Dr. Emma Kapoor", "Neurology"),
    ("Dr. Lucas Bennett", "ENT"),
    ("Dr. Amelia Wong", "Endocrinology"),
    ("Dr. James Carter", "General Practice"),
]


def build_patients() -> list[str]:
    names = [f"{first} {last}" for first in FIRST_NAMES for last in LAST_NAMES]
    return names[:220]


def seed(force: bool = False) -> dict[str, int | str]:
    init_db()
    rng = random.Random(20261227)
    today = date.today()
    with get_connection() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS demo_seed_runs (
                seed_version TEXT PRIMARY KEY,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                patient_count INTEGER NOT NULL,
                doctor_count INTEGER NOT NULL,
                appointment_count INTEGER NOT NULL
            )"""
        )
        existing = conn.execute(
            "SELECT * FROM demo_seed_runs WHERE seed_version = ?", (SEED_VERSION,)
        ).fetchone()
        if existing and not force:
            return {
                "status": "already_seeded",
                "patients": existing["patient_count"],
                "doctors": existing["doctor_count"],
                "appointments": existing["appointment_count"],
                "database": str(DB_PATH),
            }
        if force:
            conn.execute("DELETE FROM appointments")
            conn.execute("DELETE FROM patients")
            conn.execute("DELETE FROM doctors")
            conn.execute("DELETE FROM demo_seed_runs")

        conn.executemany(
            "INSERT OR IGNORE INTO patients(name) VALUES (?)",
            [(name,) for name in build_patients()],
        )
        conn.executemany(
            "INSERT OR IGNORE INTO doctors(name, specialty) VALUES (?, ?)", DOCTORS
        )
        patient_rows = conn.execute("SELECT id FROM patients ORDER BY id").fetchall()
        doctor_rows = conn.execute("SELECT id FROM doctors ORDER BY id").fetchall()
        patient_ids = [row["id"] for row in patient_rows]
        doctor_ids = [row["id"] for row in doctor_rows]

        # Spread appointments across the previous 45 days and next 60 days.
        # Each provider has a unique slot per day; the backend's own constraints
        # are still exercised by the normal create/reschedule tools.
        slots = [
            f"{hour:02d}:{minute:02d}"
            for hour in range(9, 17)
            for minute in (0, 30)
        ]
        records = []
        occupied: set[tuple[int, str, str]] = set()
        target = 900
        attempts = 0
        while len(records) < target and attempts < target * 20:
            attempts += 1
            doctor_id = rng.choice(doctor_ids)
            day = today + timedelta(days=rng.randint(-45, 60))
            slot = rng.choice(slots)
            key = (doctor_id, day.isoformat(), slot)
            if key in occupied:
                continue
            occupied.add(key)
            patient_id = rng.choice(patient_ids)
            status = "cancelled" if rng.random() < 0.075 else "scheduled"
            records.append((patient_id, doctor_id, day.isoformat(), slot, status))
        conn.executemany(
            """INSERT INTO appointments
               (patient_id, doctor_id, appointment_date, appointment_time, status)
               VALUES (?, ?, ?, ?, ?)""",
            records,
        )
        counts = {
            "patients": len(patient_ids),
            "doctors": len(doctor_ids),
            "appointments": len(records),
        }
        conn.execute(
            """INSERT INTO demo_seed_runs
               (seed_version, patient_count, doctor_count, appointment_count)
               VALUES (?, ?, ?, ?)""",
            (SEED_VERSION, counts["patients"], counts["doctors"], counts["appointments"]),
        )
    return {"status": "seeded", **counts, "database": str(DB_PATH)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed ClinicOS with synthetic demo records.")
    parser.add_argument(
        "--reset-demo-data",
        action="store_true",
        help="Replace all local patients, providers, and appointments before reseeding.",
    )
    args = parser.parse_args()
    result = seed(force=args.reset_demo_data)
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
