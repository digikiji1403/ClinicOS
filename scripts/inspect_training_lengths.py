import argparse
import json
import math
from pathlib import Path

from transformers import AutoTokenizer


def read_jsonl(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def inspect_split(tokenizer, records, split_name):
    lengths = []
    for record in records:
        prompt_text = tokenizer.apply_chat_template(
            record["messages"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        target_text = json.dumps(
            record["target"], ensure_ascii=False, separators=(",", ":")
        )
        full_text = prompt_text + target_text + tokenizer.eos_token
        encoded = tokenizer(
            full_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        prompt_chars = len(prompt_text)
        prompt_tokens = sum(
            1 for _, end in encoded["offset_mapping"] if end <= prompt_chars
        )
        total_tokens = len(encoded["input_ids"])
        lengths.append({
            "id": record["id"],
            "prompt_tokens": prompt_tokens,
            "total_tokens": total_tokens,
            "target_tokens": total_tokens - prompt_tokens,
        })

    lengths.sort(key=lambda item: item["total_tokens"], reverse=True)
    totals = [item["total_tokens"] for item in lengths]
    percentile_95 = totals[max(0, math.ceil(len(totals) * 0.95) - 1)]
    return {
        "split": split_name,
        "examples": len(lengths),
        "max_total_tokens": max(totals, default=0),
        "p95_total_tokens": percentile_95,
        "max_prompt_tokens": max((item["prompt_tokens"] for item in lengths), default=0),
        "max_target_tokens": max((item["target_tokens"] for item in lengths), default=0),
        "longest_examples": lengths[:5],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Inspect ClinicOS SFT token lengths without loading the model."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/generated"))
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    reports = []
    for split in ("train", "validation"):
        path = args.data_dir / f"{split}.jsonl"
        if not path.exists():
            raise SystemExit(f"Missing dataset split: {path}")
        reports.append(inspect_split(tokenizer, read_jsonl(path), split))

    required = max((item["max_total_tokens"] for item in reports), default=0)
    suggested = math.ceil(required / 128) * 128
    print(json.dumps({
        "status": "completed",
        "model": args.model,
        "required_max_length": required,
        "next_128_token_boundary": suggested,
        "splits": reports,
        "note": (
            "This is a tokenizer-only inspection; no model weights are loaded and "
            "no training is performed. Choose a max_length at least as large as "
            "required_max_length, subject to GPU memory."
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
