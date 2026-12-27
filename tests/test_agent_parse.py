from fastapi.testclient import TestClient

import app.main as main_module
from app.schemas import AgentProposal


class FakeLocalModel:
    def propose(self, message):
        assert message == "Find Alex"
        return AgentProposal(
            intent="find_patient",
            tool="find_patient",
            arguments={"name": "Alex"},
            requires_confirmation=False,
        )


def test_agent_parse_uses_model_and_returns_validated_proposal(monkeypatch):
    import app.llm

    monkeypatch.setattr(app.llm, "LocalHuggingFaceModel", lambda: FakeLocalModel())
    monkeypatch.setattr(main_module, "_local_model", None)
    with TestClient(main_module.app) as client:
        response = client.post("/agent/parse/json", json={"message": "Find Alex"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["tool"] == "find_patient"
    assert payload["arguments"] == {"name": "Alex"}
    assert payload["requires_confirmation"] is False
