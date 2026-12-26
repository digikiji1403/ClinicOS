import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

from scripts.validate_dataset import validate_dataset


def parse_args():
    parser = argparse.ArgumentParser(description="Train a ClinicOS LoRA SFT adapter.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/generated"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/clinicos-qwen3-lora"))
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    quality = validate_dataset(args.data_dir)
    if quality["status"] != "passed":
        raise SystemExit("Dataset quality gate failed. Run scripts.validate_dataset for details.")

    train_path = args.data_dir / "train.jsonl"
    validation_path = args.data_dir / "validation.jsonl"
    if not validation_path.exists():
        raise SystemExit(f"Missing validation file: {validation_path}")

    run_config = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model,
        "dataset_dir": str(args.data_dir),
        "dataset_quality": quality,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "max_length": args.max_length,
        "lora": {
            "rank": args.lora_rank,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "load_in_4bit": args.load_in_4bit,
        },
        "platform": platform.platform(),
        "python": platform.python_version(),
        "status": "configured" if args.dry_run else "starting",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    if args.dry_run:
        print(json.dumps(run_config, indent=2))
        return

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    if args.load_in_4bit and not torch.cuda.is_available():
        raise SystemExit("4-bit QLoRA requires a supported CUDA GPU environment.")
    if args.load_in_4bit and platform.system() == "Windows":
        raise SystemExit(
            "The 4-bit bitsandbytes path is not enabled for native Windows in this project. "
            "Use WSL2/Linux for QLoRA, or rerun without --load-in-4bit for standard LoRA."
        )

    import json as json_module

    def read_jsonl(path):
        return [json_module.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {"device_map": "auto", "use_kernels": False}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model_kwargs["quantization_config"] = quantization
    else:
        model_kwargs["dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.print_trainable_parameters()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    def encode(record):
        target_text = json.dumps(
            record["target"], ensure_ascii=False, separators=(",", ":")
        )
        # Render the prompt once, then append the supervised assistant target.
        # This avoids assuming that two separately rendered chat templates have
        # identical token prefixes (Qwen3 may format generation headers differently).
        prompt_text = tokenizer.apply_chat_template(
            record["messages"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full_text = prompt_text + target_text + tokenizer.eos_token
        encoded = tokenizer(
            full_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        input_ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]
        prompt_char_length = len(prompt_text)

        labels = [
            -100 if end <= prompt_char_length else token_id
            for token_id, (start, end) in zip(input_ids, offsets)
        ]
        # Some fast tokenizers report (0, 0) offsets for special tokens.
        # Explicitly supervise the appended end-of-turn token when retained.
        if input_ids and input_ids[-1] == tokenizer.eos_token_id:
            labels[-1] = input_ids[-1]

        if len(input_ids) > args.max_length and any(
            label != -100 for label in labels[args.max_length:]
        ):
            raise ValueError(
                f"Example {record['id']} would have its supervised target truncated "
                f"at max_length={args.max_length}. Increase --max-length so the full "
                "JSON target is included; partial-target training is not allowed."
            )

        input_ids = input_ids[:args.max_length]
        labels = labels[:args.max_length]
        if all(label == -100 for label in labels):
            raise ValueError(
                f"Example {record['id']} has no supervised assistant tokens after truncation"
            )
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }

    train_records = read_jsonl(train_path)
    validation_records = read_jsonl(validation_path)
    train_dataset = Dataset.from_list([encode(row) for row in train_records])
    validation_dataset = Dataset.from_list([encode(row) for row in validation_records])
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=5,
        fp16=torch.cuda.is_available() and not args.load_in_4bit,
        bf16=False,
        gradient_checkpointing=True,
        optim="adamw_torch",
        report_to="none",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=collator,
        processing_class=tokenizer,
    )
    result = trainer.train()
    trainer.save_model(str(args.output_dir / "adapter"))
    tokenizer.save_pretrained(str(args.output_dir / "adapter"))
    run_config["status"] = "completed"
    run_config["train_metrics"] = result.metrics
    run_config["eval_metrics"] = trainer.evaluate()
    (args.output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    print(json.dumps(run_config, indent=2))


if __name__ == "__main__":
    main()
