import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from pydantic import ValidationError

from app.agent import validate_agent_proposal
from app.registry import TOOL_CONFIG
from app.schemas import AgentProposal

SPLITS = ("train", "validation", "test")
CATEGORY_TO_TOOL = {
    "create": "create_appointment",
    "reschedule": "reschedule_appointment",
    "cancel": "cancel_appointment",
    "list": "list_appointments",
    "availability": "check_doctor_availability",
    "find_patient": "find_patient",
    "clarification": None,
}


def normalize_prompt(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip()


def validate_dataset(directory: Path) -> dict:
    errors = []
    warnings = []
    records_by_split = {}
    group_to_split = {}
    prompt_to_splits = defaultdict(set)
    prompt_counts = Counter()
    all_ids = set()
    category_counts = Counter()
    group_counts = Counter()

    for split in SPLITS:
        path = directory / f"{split}.jsonl"
        if not path.exists():
            errors.append(f"Missing split file: {path}")
            records_by_split[split] = []
            continue
        records = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path}:{line_number}: invalid JSON: {exc}")
                continue
            records.append(record)
            record_id = record.get("id")
            if not record_id or record_id in all_ids:
                errors.append(f"{path}:{line_number}: missing or duplicate id {record_id!r}")
            all_ids.add(record_id)
            if record.get("split") != split:
                errors.append(f"{record_id}: stored split does not match {split}")
            group = record.get("split_group")
            if not group:
                errors.append(f"{record_id}: missing split_group")
            elif group in group_to_split and group_to_split[group] != split:
                errors.append(f"{record_id}: split_group {group!r} leaks across splits")
            else:
                group_to_split[group] = split
            category = record.get("category")
            category_counts[category] += 1
            group_counts[(split, group)] += 1
            expected_tool = CATEGORY_TO_TOOL.get(category, "UNKNOWN")
            if expected_tool == "UNKNOWN":
                errors.append(f"{record_id}: unknown category {category!r}")
            messages = record.get("messages")
            if not isinstance(messages, list) or not messages:
                errors.append(f"{record_id}: messages must be a non-empty list")
                continue
            user_messages = [m for m in messages if m.get("role") == "user"]
            if len(user_messages) != 1 or not user_messages[0].get("content", "").strip():
                errors.append(f"{record_id}: expected exactly one non-empty user message")
            else:
                normalized_prompt = normalize_prompt(user_messages[0]["content"])
                prompt_to_splits[normalized_prompt].add(split)
                prompt_counts[normalized_prompt] += 1
            try:
                proposal = AgentProposal.model_validate(record.get("target"))
                if category == "clarification":
                    if not proposal.requires_clarification or proposal.tool is not None:
                        errors.append(f"{record_id}: clarification target must have no tool and require clarification")
                else:
                    if proposal.tool != expected_tool:
                        errors.append(f"{record_id}: category {category!r} expects tool {expected_tool!r}")
                    schema = TOOL_CONFIG[proposal.tool][0]
                    schema.model_validate(proposal.arguments)
                    expected_confirmation = TOOL_CONFIG[proposal.tool][2]
                    if proposal.requires_confirmation != expected_confirmation:
                        errors.append(f"{record_id}: confirmation flag conflicts with backend tool policy")
                    if proposal.requires_clarification:
                        errors.append(f"{record_id}: executable tool example unexpectedly requires clarification")
                validated = validate_agent_proposal(proposal)
                if validated.model_dump() != proposal.model_dump():
                    warnings.append(f"{record_id}: backend normalization changes the target")
            except (ValidationError, KeyError, TypeError, AttributeError) as exc:
                errors.append(f"{record_id}: invalid target: {exc}")
        records_by_split[split] = records

    cross_split_duplicates = [prompt for prompt, splits in prompt_to_splits.items() if len(splits) > 1]
    duplicate_prompts = [prompt for prompt, count in prompt_counts.items() if count > 1]
    if cross_split_duplicates:
        errors.append(f"{len(cross_split_duplicates)} normalized prompts appear across multiple splits")
    if duplicate_prompts:
        errors.append(f"{len(duplicate_prompts)} normalized prompts are duplicated in the dataset")
    if not records_by_split.get("train"):
        errors.append("Training split is empty")
    if not records_by_split.get("validation"):
        warnings.append("Validation split is empty")
    if not records_by_split.get("test"):
        errors.append("Test split is empty")

    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        errors.append("Missing manifest.json")
    else:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected_hashes = manifest.get("file_sha256", {})
            for split in SPLITS:
                filename = f"{split}.jsonl"
                expected_hash = expected_hashes.get(filename)
                path = directory / filename
                if not expected_hash:
                    errors.append(f"Manifest is missing SHA-256 for {filename}")
                elif path.exists():
                    import hashlib
                    actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                    if actual_hash != expected_hash:
                        errors.append(f"SHA-256 mismatch for {filename}; dataset files changed after generation")
        except (json.JSONDecodeError, OSError, AttributeError) as exc:
            errors.append(f"Invalid manifest.json: {exc}")

    total = sum(len(records) for records in records_by_split.values())
    return {
        "status": "passed" if not errors else "failed",
        "total_examples": total,
        "split_counts": {split: len(records) for split, records in records_by_split.items()},
        "category_counts": dict(category_counts),
        "unique_prompt_count": len(prompt_to_splits),
        "unique_template_groups": len(group_to_split),
        "cross_split_group_leaks": 0 if not any("leaks across splits" in e for e in errors) else None,
        "cross_split_duplicate_prompts": len(cross_split_duplicates),
        "duplicate_prompts_total": len(duplicate_prompts),
        "errors": errors,
        "warnings": warnings,
    }


def main():
    parser = argparse.ArgumentParser(description="Validate ClinicOS JSONL dataset quality.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/generated"))
    parser.add_argument("--output", type=Path, default=Path("runs/data_quality/report.json"))
    args = parser.parse_args()
    report = validate_dataset(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
