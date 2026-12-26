from app import database
from scripts.seed_demo_data import seed


def test_demo_seed_is_rich_and_idempotent(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "clinic-demo.db")

    first = seed(force=True)
    second = seed()

    assert first["status"] == "seeded"
    assert first["patients"] >= 220
    assert first["doctors"] == 12
    assert first["appointments"] == 900
    assert second["status"] == "already_seeded"
    assert second["appointments"] == 900

    with database.get_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0] >= 220
        assert conn.execute("SELECT COUNT(*) FROM doctors").fetchone()[0] == 12
        assert conn.execute("SELECT COUNT(*) FROM appointments").fetchone()[0] == 900
