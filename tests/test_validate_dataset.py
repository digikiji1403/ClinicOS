import json
from pathlib import Path

from scripts.generate_dataset import generate_dataset
from scripts.validate_dataset import validate_dataset


def test_quality_gate_accepts_generated_grouped_dataset(tmp_path: Path):
    generate_dataset(total=600, seed=42, output_dir=tmp_path)
    report = validate_dataset(tmp_path)
    assert report["status"] == "passed", report["errors"]
    assert report["total_examples"] == 1160
    assert report["cross_split_duplicate_prompts"] == 0


def test_quality_gate_rejects_cross_split_duplicate_prompt(tmp_path: Path):
    generate_dataset(total=600, seed=42, output_dir=tmp_path)
    train_path = tmp_path / "train.jsonl"
    test_path = tmp_path / "test.jsonl"
    train_record = json.loads(train_path.read_text(encoding="utf-8").splitlines()[0])
    test_lines = test_path.read_text(encoding="utf-8").splitlines()
    test_record = json.loads(test_lines[0])
    test_record["messages"][-1]["content"] = train_record["messages"][-1]["content"]
    test_lines[0] = json.dumps(test_record)
    test_path.write_text("\n".join(test_lines) + "\n", encoding="utf-8")
    report = validate_dataset(tmp_path)
    assert report["status"] == "failed"
    assert report["cross_split_duplicate_prompts"] == 1
