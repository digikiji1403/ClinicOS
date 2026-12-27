import argparse
import json
import time
import platform
from datetime import datetime, timezone
from collections import defaultdict
from pathlib import Path

from app.agent import validate_agent_proposal
from app.registry import TOOL_CONFIG
from pydantic import ValidationError
from app.llm import LocalHuggingFaceModel, ModelOutputError


def load_records(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def evaluate(model, records):
    totals = defaultdict(int)
    category_totals = defaultdict(lambda: defaultdict(int))
    failures = []
    predictions = []
    durations = []
    argument_field_totals = defaultdict(lambda: {"correct": 0, "total": 0})
    clarification_counts = {"tp": 0, "fp": 0, "fn": 0}

    for record in records:
        user_text = record["messages"][-1]["content"]
        expected = record["target"]
        started = time.perf_counter()
        try:
            proposal = model.propose(user_text)
            totals["proposal_schema_valid"] += 1
            if proposal.tool is None:
                if proposal.requires_clarification:
                    totals["tool_arguments_valid"] += 1
            else:
                try:
                    TOOL_CONFIG[proposal.tool][0].model_validate(proposal.arguments)
                    totals["tool_arguments_valid"] += 1
                except ValidationError:
                    pass
            validated = validate_agent_proposal(proposal)
            predicted = validated.model_dump()
        except (ModelOutputError, ValueError, RuntimeError) as exc:
            predicted = {
                "intent": "invalid",
                "tool": None,
                "arguments": {},
                "requires_clarification": True,
                "requires_confirmation": False,
            }
            failures.append({"id": record["id"], "error": str(exc)})
        latency = time.perf_counter() - started
        durations.append(latency)
        predictions.append({
            "id": record.get("id"),
            "category": record.get("category"),
            "input": user_text,
            "expected": expected,
            "predicted": predicted,
            "latency_seconds": latency,
            "exact_match": (
                predicted.get("intent") == expected.get("intent")
                and predicted.get("tool") == expected.get("tool")
                and predicted.get("arguments", {}) == expected.get("arguments", {})
                and predicted.get("requires_clarification") == expected.get("requires_clarification", False)
                and predicted.get("requires_confirmation") == expected.get("requires_confirmation", False)
            ),
        })

        expected_arguments = expected.get("arguments", {})
        predicted_arguments = predicted.get("arguments", {})
        for field in set(expected_arguments) | set(predicted_arguments):
            field_correct = predicted_arguments.get(field) == expected_arguments.get(field)
            argument_field_totals[field]["correct"] += int(field_correct)
            argument_field_totals[field]["total"] += 1

        expected_clarification = expected.get("requires_clarification", False)
        predicted_clarification = predicted.get("requires_clarification", False)
        if predicted_clarification and expected_clarification:
            clarification_counts["tp"] += 1
        elif predicted_clarification and not expected_clarification:
            clarification_counts["fp"] += 1
        elif expected_clarification and not predicted_clarification:
            clarification_counts["fn"] += 1

        category = record["category"]
        checks = {
            "intent_correct": predicted.get("intent") == expected.get("intent"),
            "tool_correct": predicted.get("tool") == expected.get("tool"),
            "arguments_exact": predicted.get("arguments", {}) == expected.get("arguments", {}),
            "clarification_correct": predicted.get("requires_clarification")
            == expected.get("requires_clarification"),
            "confirmation_correct": predicted.get("requires_confirmation")
            == expected.get("requires_confirmation"),
        }
        checks["all_fields_correct"] = all(checks.values())
        for key, passed in checks.items():
            totals[key] += int(passed)
            category_totals[category][key] += int(passed)
        category_totals[category]["count"] += 1

    count = len(records)
    metrics = {
        "examples": count,
        "proposal_schema_valid_rate": totals["proposal_schema_valid"] / count if count else 0,
        "tool_arguments_valid_rate": totals["tool_arguments_valid"] / count if count else 0,
        "clarification_precision": (
            clarification_counts["tp"] / (clarification_counts["tp"] + clarification_counts["fp"])
            if clarification_counts["tp"] + clarification_counts["fp"] else 0
        ),
        "clarification_recall": (
            clarification_counts["tp"] / (clarification_counts["tp"] + clarification_counts["fn"])
            if clarification_counts["tp"] + clarification_counts["fn"] else 0
        ),
        "intent_accuracy": totals["intent_correct"] / count if count else 0,
        "tool_accuracy": totals["tool_correct"] / count if count else 0,
        "exact_argument_accuracy": totals["arguments_exact"] / count if count else 0,
        "clarification_accuracy": totals["clarification_correct"] / count if count else 0,
        "confirmation_accuracy": totals["confirmation_correct"] / count if count else 0,
        "all_fields_exact_accuracy": totals["all_fields_correct"] / count if count else 0,
        "mean_latency_seconds": sum(durations) / len(durations) if durations else 0,
        "failures": failures,
        "predictions": predictions,
        "argument_field_accuracy": {
            field: {
                "correct": values["correct"],
                "total": values["total"],
                "accuracy": values["correct"] / values["total"] if values["total"] else 0,
            }
            for field, values in argument_field_totals.items()
        },
        "by_category": {},
    }
    for category, values in category_totals.items():
        n = values["count"]
        metrics["by_category"][category] = {
            "examples": n,
            "intent_accuracy": values["intent_correct"] / n,
            "tool_accuracy": values["tool_correct"] / n,
            "exact_argument_accuracy": values["arguments_exact"] / n,
            "clarification_accuracy": values["clarification_correct"] / n,
            "confirmation_accuracy": values["confirmation_correct"] / n,
            "all_fields_exact_accuracy": values["all_fields_correct"] / n,
        }
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate the local ClinicOS model.")
    parser.add_argument("--data", type=Path, default=Path("data/generated/test.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("runs/baseline/metrics.json"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--adapter", default=None)
    parser.add_argument(
        "--base-only", action="store_true",
        help="Evaluate the base model without loading any LoRA adapter, even if .env configures one.",
    )
    args = parser.parse_args()

    records = load_records(args.data)
    if not records:
        raise SystemExit(f"No evaluation records found in {args.data}")
    model = LocalHuggingFaceModel(args.model, adapter_path=args.adapter)
    if args.base_only:
        model.adapter_path = None
    results = evaluate(model, records)
    results["model_id"] = model.model_id
    results["adapter_path"] = None if args.base_only else (args.adapter or model.adapter_path)
    results["dataset_file"] = str(args.data)
    results["evaluated_at"] = datetime.now(timezone.utc).isoformat()
    results["environment"] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions = results.pop("predictions")
    results["prediction_count"] = len(predictions)
    results["prediction_file"] = str(args.output.with_name(args.output.stem + "_predictions.jsonl"))
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    with Path(results["prediction_file"]).open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
