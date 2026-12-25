import os
import sqlite3

from dotenv import load_dotenv

load_dotenv()
from contextlib import contextmanager
from pathlib import Path

DB_PATH = Path(os.getenv("CLINICOS_DB_PATH", "data/clinicos.db"))


@contextmanager
def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db():
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS patients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL COLLATE NOCASE UNIQUE
            );

            CREATE TABLE IF NOT EXISTS doctors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL COLLATE NOCASE UNIQUE,
                specialty TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS appointments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id INTEGER NOT NULL REFERENCES patients(id),
                doctor_id INTEGER NOT NULL REFERENCES doctors(id),
                appointment_date TEXT NOT NULL,
                appointment_time TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('scheduled', 'cancelled')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )

        patients = ["Alex Morgan", "Rahul Mehta", "Priya Shah", "Jordan Lee"]
        doctors = [
            ("Dr. Asha Rao", "General Practice"),
            ("Dr. Kabir Sharma", "Dermatology"),
            ("Dr. Mira Sen", "Cardiology"),
        ]
        conn.executemany(
            "INSERT OR IGNORE INTO patients(name) VALUES (?)",
            [(name,) for name in patients],
        )
        conn.executemany(
            "INSERT OR IGNORE INTO doctors(name, specialty) VALUES (?, ?)",
            doctors,
        )


def reset_db_for_tests(path: Path):
    global DB_PATH
    DB_PATH = path
    if path.exists():
        path.unlink()
    init_db()
