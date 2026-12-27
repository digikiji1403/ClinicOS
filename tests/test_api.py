from datetime import date, timedelta
import os

# Unit tests must not download or initialize the real local LLM at app startup.
os.environ["CLINICOS_EAGER_LOAD_MODEL"] = "0"

from fastapi.testclient import TestClient

from app.database import reset_db_for_tests
from app.main import app


def setup_function():
    reset_db_for_tests(__import__("pathlib").Path("data/test_clinicos.db"))


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


def test_write_tool_requires_confirmation():
    with TestClient(app) as client:
        response = client.post("/tools/execute", json={
            "tool": "create_appointment",
            "arguments": {
                "patient_name": "Alex Morgan",
                "doctor_name": "Dr. Asha Rao",
                "appointment_date": (date.today() + timedelta(days=1)).isoformat(),
                "appointment_time": "10:00"
            }
        })
        assert response.status_code == 200
        assert response.json()["status"] == "confirmation_required"
        assert response.json()["confirmation_token"]


def test_create_then_list_appointment():
    with TestClient(app) as client:
        arguments = {
            "patient_name": "Alex Morgan",
            "doctor_name": "Dr. Asha Rao",
            "appointment_date": (date.today() + timedelta(days=1)).isoformat(),
            "appointment_time": "10:00"
        }
        pending = client.post("/tools/execute", json={
            "tool": "create_appointment",
            "arguments": arguments
        })
        assert pending.json()["status"] == "confirmation_required"

        create = client.post("/tools/execute", json={
            "tool": "create_appointment",
            "confirmation_token": pending.json()["confirmation_token"],
            "arguments": arguments
        })
        assert create.json()["status"] == "success"
        appointment_id = create.json()["result"]["appointment_id"]

        listed = client.post("/tools/execute", json={
            "tool": "list_appointments",
            "arguments": {"appointment_date": (date.today() + timedelta(days=1)).isoformat()}
        })
        assert listed.json()["status"] == "success"
        assert listed.json()["result"][0]["id"] == appointment_id


def test_upcoming_appointment_list_filters_past_status_and_applies_limit():
    from app.database import get_connection

    yesterday = (date.today() - timedelta(days=1)).isoformat()
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    day_after = (date.today() + timedelta(days=2)).isoformat()
    with get_connection() as conn:
        conn.executemany(
            """INSERT INTO appointments
               (patient_id, doctor_id, appointment_date, appointment_time, status)
               VALUES (1, 1, ?, ?, ?)""",
            [
                (yesterday, "09:00", "scheduled"),
                (tomorrow, "10:00", "scheduled"),
                (tomorrow, "11:00", "cancelled"),
                (day_after, "09:00", "scheduled"),
            ],
        )

    with TestClient(app) as client:
        limited = client.post("/tools/execute", json={
            "tool": "list_appointments",
            "arguments": {"upcoming_only": True, "limit": 1},
        })
        assert limited.status_code == 200
        assert limited.json()["status"] == "success"
        assert len(limited.json()["result"]) == 1
        assert limited.json()["result"][0]["date"] == tomorrow
        assert limited.json()["result"][0]["status"] == "scheduled"

        default_limit = client.post("/tools/execute", json={
            "tool": "list_appointments",
            "arguments": {"upcoming_only": True},
        })
        assert [row["date"] for row in default_limit.json()["result"]] == [tomorrow, day_after]


def test_find_patient():
    with TestClient(app) as client:
        response = client.post("/tools/execute", json={
            "tool": "find_patient",
            "arguments": {"name": "Alex"}
        })
        assert response.json()["result"][0]["name"] == "Alex Morgan"


def test_invalid_arguments_are_rejected():
    with TestClient(app) as client:
        response = client.post("/tools/execute", json={
            "tool": "create_appointment",
            "arguments": {"patient_name": "Alex Morgan"}
        })
        assert response.json()["status"] == "error"


def test_confirmation_token_is_bound_to_exact_action_and_single_use():
    with TestClient(app) as client:
        original_arguments = {
            "patient_name": "Alex Morgan",
            "doctor_name": "Dr. Asha Rao",
            "appointment_date": (date.today() + timedelta(days=2)).isoformat(),
            "appointment_time": "11:00"
        }
        pending = client.post("/tools/execute", json={
            "tool": "create_appointment",
            "arguments": original_arguments
        }).json()
        token = pending["confirmation_token"]

        changed_arguments = {**original_arguments, "appointment_time": "12:00"}
        mismatch = client.post("/tools/execute", json={
            "tool": "create_appointment",
            "confirmation_token": token,
            "arguments": changed_arguments
        })
        assert mismatch.json()["status"] == "error"

        replay = client.post("/tools/execute", json={
            "tool": "create_appointment",
            "confirmation_token": token,
            "arguments": original_arguments
        })
        assert replay.json()["status"] == "error"


def test_confirmation_is_stored_as_hash_and_consumed_once():
    from app.database import create_confirmation, consume_confirmation, get_connection

    arguments = {"appointment_id": 1001, "new_date": "2027-02-12", "new_time": "09:00"}
    token = "test-persistent-confirmation-token"
    create_confirmation(token, "reschedule_appointment", arguments)

    with get_connection() as conn:
        row = conn.execute("SELECT token_hash FROM confirmation_tokens").fetchone()
        assert row is not None
        assert row["token_hash"] != token

    assert consume_confirmation(token, "reschedule_appointment", arguments) is True
    assert consume_confirmation(token, "reschedule_appointment", arguments) is False


def test_mismatched_confirmation_attempt_consumes_token():
    from app.database import create_confirmation, consume_confirmation

    token = "test-mismatch-confirmation-token"
    arguments = {"appointment_id": 1001, "new_date": "2027-02-12", "new_time": "09:00"}
    create_confirmation(token, "reschedule_appointment", arguments)

    assert consume_confirmation(
        token, "reschedule_appointment",
        {"appointment_id": 1001, "new_date": "2027-02-12", "new_time": "10:00"},
    ) is False
    assert consume_confirmation(token, "reschedule_appointment", arguments) is False


def test_audit_events_endpoint_records_tool_activity():
    from app.database import record_audit_event

    record_audit_event("test_event", "list_appointments", "success", {"source": "test"})
    with TestClient(app) as client:
        response = client.get("/audit-events?limit=10")
        assert response.status_code == 200
        assert response.json()["data"][0]["event_type"] == "test_event"


def test_live_dashboard_and_read_apis():
    with TestClient(app) as client:
        summary = client.get("/dashboard/summary")
        assert summary.status_code == 200
        assert summary.json()["patients_total"] == 4
        assert summary.json()["doctors_total"] == 3
        assert summary.json()["source"] == "synthetic_local_database"

        assert client.get("/appointments").json()["data"] == []
        assert len(client.get("/patients").json()["data"]) == 4
        assert len(client.get("/doctors").json()["data"]) == 3



def test_model_warmup_endpoint_uses_cached_model(monkeypatch):
    import app.main as main

    class FakeModel:
        is_loaded = True

        def warmup(self):
            return {"status": "ready", "model_id": "test-model", "device": "cpu"}

    monkeypatch.setattr(main, "_local_model", FakeModel())
    with TestClient(app) as client:
        response = client.post("/agent/warmup")
        assert response.status_code == 200
        assert response.json()["status"] == "ready"
        assert client.get("/health").json()["model_loaded"] is True
    monkeypatch.setattr(main, "_local_model", None)



def test_agent_parse_stream_emits_incremental_tokens_and_validated_proposal(monkeypatch):
    import threading
    import app.main as main
    from app.schemas import AgentProposal

    class FakeStreamer:
        def __init__(self):
            self.chunks = iter(['{"intent":', ' "check_availability"}'])

        def __iter__(self):
            return self

        def __next__(self):
            return next(self.chunks)

    class FakeModel:
        is_loaded = True

        def prepare_stream(self, message):
            assert message == "check clinic availability"
            return FakeStreamer(), {}, threading.Event()

        def run_stream(self, streamer, generation_kwargs, stop_event):
            return {"generation_ms": 1.0, "device": "cpu", "stopped": False}

        def validate_stream_output(self, generated_text):
            assert generated_text == '{"intent": "check_availability"}'
            return AgentProposal(
                intent="check_availability",
                tool=None,
                arguments={},
                requires_clarification=True,
                requires_confirmation=False,
            )

    monkeypatch.setattr(main, "_local_model", FakeModel())
    with TestClient(app) as client:
        response = client.post(
            "/agent/parse",
            json={"message": "check clinic availability"},
        )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert "event: token\ndata:" in response.text
        assert '"text":' in response.text
        assert "event: proposal\ndata:" in response.text
        assert "event: done\ndata: {}" in response.text

        from app.database import list_request_metrics
        metric = next(
            row for row in list_request_metrics(20)
            if row["path"] == "/agent/parse"
        )
        assert metric["prompt_fingerprint"]
        assert len(metric["prompt_fingerprint"]) == 16
    monkeypatch.setattr(main, "_local_model", None)


def test_agent_diagnostics_is_safe_before_model_load(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main, "_local_model", None)
    with TestClient(app) as client:
        response = client.get("/agent/diagnostics")
        assert response.status_code == 200
        assert response.json() == {"model_loaded": False, "last_inference": None}


def test_agent_profile_uses_model_profile_method(monkeypatch):
    import app.main as main

    class FakeModel:
        is_loaded = True

        def profile_prompt(self, message):
            from threading import current_thread
            return {
                "prompt_tokens": 123,
                "prefill_ms": 4.5,
                "message": message,
                "worker": current_thread().name,
            }

    monkeypatch.setattr(main, "_local_model", FakeModel())
    with TestClient(app) as client:
        response = client.post("/agent/profile", json={"message": "check availability"})
        assert response.status_code == 200
        assert response.json()["prompt_tokens"] == 123
        assert response.json()["message"] == "check availability"
        assert response.json()["worker"].startswith("clinicos-inference")



def test_agent_message_rejects_oversized_and_unknown_fields():
    with TestClient(app) as client:
        too_long = client.post("/agent/parse", json={"message": "x" * 4001})
        assert too_long.status_code == 422
        extra = client.post("/agent/parse", json={
            "message": "check availability",
            "unexpected": "not allowed",
        })
        assert extra.status_code == 422


def test_tool_request_rejects_oversized_nested_arguments():
    with TestClient(app) as client:
        response = client.post("/tools/execute", json={
            "tool": "find_patient",
            "arguments": {"name": "x" * 1001},
        })
        assert response.status_code == 422


def test_cors_accepts_loopback_and_explicit_https_origins_only():
    from app.main import _validated_cors_origins

    assert _validated_cors_origins(
        "http://localhost:5173,https://clinic-demo.example.com"
    ) == ["http://localhost:5173", "https://clinic-demo.example.com"]

    import pytest
    with pytest.raises(RuntimeError):
        _validated_cors_origins("*")
    with pytest.raises(RuntimeError):
        _validated_cors_origins("http://clinic-demo.example.com")
    with pytest.raises(RuntimeError):
        _validated_cors_origins("https://clinic-demo.example.com/untrusted-path")


def test_health_distinguishes_api_from_model_readiness(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main, "_local_model", None)
    with TestClient(app) as client:
        payload = client.get("/health").json()
        assert payload["api_status"] == "ok"
        assert payload["status"] == "ok"
        assert payload["readiness"] == "not_ready"
        assert payload["model_loaded"] is False
        assert payload["model_ready"] is False


def test_request_metrics_record_latency_without_raw_prompt():
    from app.database import list_request_metrics

    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200

    rows = list_request_metrics(10)
    health_row = next(row for row in rows if row["path"] == "/health")
    assert health_row["status_code"] == 200
    assert health_row["latency_ms"] >= 0
    assert "prompt" not in health_row
