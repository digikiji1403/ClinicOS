from app.schemas import AgentProposal
from scripts.evaluate import evaluate


class FakeModel:
    def propose(self, message):
        return AgentProposal(
            intent="find_patient",
            tool="find_patient",
            arguments={"name": "Alex"},
            requires_confirmation=False,
        )


def test_evaluator_reports_exact_and_per_field_metrics():
    records = [{
        "id": "eval_1",
        "category": "find_patient",
        "messages": [{"role": "user", "content": "Find Alex"}],
        "target": {
            "intent": "find_patient",
            "tool": "find_patient",
            "arguments": {"name": "Alex"},
            "requires_clarification": False,
            "requires_confirmation": False,
        },
    }]
    metrics = evaluate(FakeModel(), records)
    assert metrics["examples"] == 1
    assert metrics["tool_accuracy"] == 1.0
    assert metrics["exact_argument_accuracy"] == 1.0
    assert metrics["argument_field_accuracy"]["name"]["accuracy"] == 1.0
    assert metrics["predictions"][0]["exact_match"] is True
    assert metrics["predictions"][0]["id"] == "eval_1"
