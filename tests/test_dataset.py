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
    assert manifest["actual_examples"] == 350
    assert manifest["train_only_augmentation_examples"] == 170
    all_records = []
    for split in ("train", "validation", "test"):
        file_path = tmp_path / f"{split}.jsonl"
        assert file_path.exists()
        records = [json.loads(line) for line in file_path.read_text().splitlines()]
        assert all(record["split"] == split for record in records)
        all_records.extend(records)

    assert len(all_records) == 350
    group_splits = {}
    for record in all_records:
        previous = group_splits.setdefault(record["split_group"], record["split"])
        assert previous == record["split"]
    assert {record["split"] for record in all_records} == {
        "train", "validation", "test"
    }
    assert (tmp_path / "manifest.json").exists()
    assert (tmp_path / "DATA_CARD.md").exists()
