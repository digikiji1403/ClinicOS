import hashlib
import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
DB_PATH = Path(os.getenv("CLINICOS_DB_PATH", "data/clinicos.db"))


@contextmanager
def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 15000")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def hash_confirmation_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_confirmation(token: str, tool: str, arguments: dict, ttl_seconds: int = 300):
    now = time.time()
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO confirmation_tokens
               (token_hash, tool, arguments_json, expires_at, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (hash_confirmation_token(token), tool,
             json.dumps(arguments, sort_keys=True, separators=(",", ":")),
             now + ttl_seconds, now),
        )


def consume_confirmation(token: str, tool: str, arguments: dict) -> bool:
    """Atomically consume a token on first attempt, even if the payload mismatches."""
    now = time.time()
    token_hash = hash_confirmation_token(token)
    arguments_json = json.dumps(arguments, sort_keys=True, separators=(",", ":"))
    with get_connection() as conn:
        row = conn.execute(
            """DELETE FROM confirmation_tokens
               WHERE token_hash = ?
               RETURNING tool, arguments_json, expires_at""",
            (token_hash,),
        ).fetchone()
        conn.execute("DELETE FROM confirmation_tokens WHERE expires_at < ?", (now,))
        return bool(
            row
            and row["expires_at"] >= now
            and row["tool"] == tool
            and row["arguments_json"] == arguments_json
        )


def record_audit_event(event_type: str, tool: str | None, status: str,
                       details: dict | None = None):
    with get_connection() as conn:
        # Also supports older local SQLite files created before audit logging shipped.
        conn.execute(
            """CREATE TABLE IF NOT EXISTS audit_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                tool TEXT,
                status TEXT NOT NULL,
                details_json TEXT NOT NULL DEFAULT '{}',
                created_at REAL NOT NULL
            )"""
        )
        conn.execute(
            """INSERT INTO audit_events (event_type, tool, status, details_json, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (event_type, tool, status,
             json.dumps(details or {}, sort_keys=True, default=str), time.time()),
        )


def list_audit_events(limit: int = 50):
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT id, event_type, tool, status, details_json, created_at
               FROM audit_events ORDER BY id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    events = []
    for row in rows:
        item = dict(row)
        item["details"] = json.loads(item.pop("details_json"))
        events.append(item)
    return events



def record_request_metric(method: str, path: str, status_code: int,
                         latency_ms: float, request_size_bytes: int,
                         prompt_fingerprint: str | None = None):
    """Persist minimal request telemetry; never store raw request or prompt text."""
    with get_connection() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS request_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                method TEXT NOT NULL,
                path TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                request_size_bytes INTEGER NOT NULL DEFAULT 0,
                prompt_fingerprint TEXT,
                created_at REAL NOT NULL
            )"""
        )
        conn.execute(
            """INSERT INTO request_metrics
               (method, path, status_code, latency_ms, request_size_bytes,
                prompt_fingerprint, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (method[:10], path[:200], int(status_code), round(float(latency_ms), 3),
             max(0, int(request_size_bytes)), prompt_fingerprint, time.time()),
        )


def list_request_metrics(limit: int = 100):
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT id, method, path, status_code, latency_ms,
                      request_size_bytes, prompt_fingerprint, created_at
               FROM request_metrics ORDER BY id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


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

            CREATE INDEX IF NOT EXISTS idx_appointments_date_status
                ON appointments(appointment_date, status);
            CREATE INDEX IF NOT EXISTS idx_appointments_doctor_slot
                ON appointments(doctor_id, appointment_date, appointment_time, status);
            CREATE INDEX IF NOT EXISTS idx_appointments_patient
                ON appointments(patient_id, appointment_date);

            CREATE TABLE IF NOT EXISTS confirmation_tokens (
                token_hash TEXT PRIMARY KEY,
                tool TEXT NOT NULL,
                arguments_json TEXT NOT NULL,
                expires_at REAL NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_confirmation_expiry
                ON confirmation_tokens(expires_at);

            CREATE TABLE IF NOT EXISTS audit_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                tool TEXT,
                status TEXT NOT NULL,
                details_json TEXT NOT NULL DEFAULT '{}',
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_audit_created
                ON audit_events(created_at DESC);

            CREATE TABLE IF NOT EXISTS request_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                method TEXT NOT NULL,
                path TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                request_size_bytes INTEGER NOT NULL DEFAULT 0,
                prompt_fingerprint TEXT,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_request_metrics_created
                ON request_metrics(created_at DESC);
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
