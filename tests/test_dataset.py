import json
from pathlib import Path

from scripts.generate_dataset import generate_dataset, group_split


def test_group_split_is_deterministic_and_grouped():
    assert group_split("template_a") == group_split("template_a")
    assert group_split("create_0") == "train"
    assert group_split("create_8") == "validation"
    assert group_split("create_9") == "test"


def test_dataset_generation_creates_valid_grouped_splits(tmp_path: Path):
    manifest = generate_dataset(total=180, seed=7, output_dir=tmp_path)
    assert manifest["actual_examples"] == 820
    assert manifest["train_only_augmentation_examples"] == 640
    all_records = []
    for split in ("train", "validation", "test"):
        file_path = tmp_path / f"{split}.jsonl"
        assert file_path.exists()
        records = [json.loads(line) for line in file_path.read_text().splitlines()]
        assert all(record["split"] == split for record in records)
        all_records.extend(records)

    assert len(all_records) == 820
    group_splits = {}
    for record in all_records:
        previous = group_splits.setdefault(record["split_group"], record["split"])
        assert previous == record["split"]
    assert {record["split"] for record in all_records} == {
        "train", "validation", "test"
    }
    assert (tmp_path / "manifest.json").exists()
    assert (tmp_path / "DATA_CARD.md").exists()


def test_exact_next_five_request_is_held_out_with_correct_target(tmp_path: Path):
    generate_dataset(total=180, seed=7, output_dir=tmp_path)
    test_records = [
        json.loads(line)
        for line in (tmp_path / "test.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    record = next(
        row for row in test_records
        if row["messages"][-1]["content"] == "Show me the next 5 appointments scheduled at the clinic."
    )
    assert record["category"] == "list"
    assert record["target"]["tool"] == "list_appointments"
    assert record["target"]["requires_clarification"] is False
    assert record["target"]["arguments"] == {"upcoming_only": True, "limit": 5}
