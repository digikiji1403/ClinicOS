import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Summarize baseline prediction errors for ClinicOS."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("runs/baseline/metrics_predictions.jsonl"),
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(
            f"Prediction file not found: {args.input}. Run python -m scripts.evaluate first."
        )

    records = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    errors = [record for record in records if not record.get("exact_match", False)]

    print(json.dumps({
        "total_examples": len(records),
        "exact_matches": len(records) - len(errors),
        "mismatches": len(errors),
    }, indent=2))

    for record in errors:
        expected = record.get("expected", {})
        predicted = record.get("predicted", {})
        print("\n" + "=" * 78)
        print(f"ID: {record.get('id')} | CATEGORY: {record.get('category')}")
        print(f"INPUT: {record.get('input')}")
        print("FIELD DIFFERENCES:")
        fields = (
            "intent",
            "tool",
            "arguments",
            "requires_clarification",
            "requires_confirmation",
        )
        for field in fields:
            expected_value = expected.get(field, False if field.startswith("requires_") else None)
            predicted_value = predicted.get(field, False if field.startswith("requires_") else None)
            if expected_value != predicted_value:
                print(f"  {field}")
                print(f"    expected:  {json.dumps(expected_value, ensure_ascii=False)}")
                print(f"    predicted: {json.dumps(predicted_value, ensure_ascii=False)}")
        if record.get("latency_seconds") is not None:
            print(f"LATENCY: {record['latency_seconds']:.2f}s")


if __name__ == "__main__":
    main()
