"""Publish the local ClinicOS PEFT adapter (or a merged model) to Hugging Face."""
import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

_ALLOWED_EXACT = {
    "config.json", "generation_config.json", "adapter_config.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "chat_template.jinja", "vocab.json", "vocab.txt",
    "merges.txt",
}
_ALLOWED_SUFFIXES = (".safetensors", ".model", ".gguf", ".onnx")
_IGNORED_PARTS = {
    "__pycache__", "checkpoints", "checkpoint", "optimizer", "optim",
    "logs", "runs", "wandb", "tensorboard",
}


def is_publishable_file(path: Path) -> bool:
    """Allow model/config/tokenizer artifacts only; reject training debris."""
    if any(part.lower() in _IGNORED_PARTS or part.lower().startswith("checkpoint-") for part in path.parts):
        return False
    name = path.name.lower()
    if name.startswith("checkpoint-") or "optimizer" in name or name.endswith((".log", ".jsonl")):
        return False
    return (
        name in _ALLOWED_EXACT
        or name.startswith(("tokenizer", "vocab", "merges"))
        or name.endswith(_ALLOWED_SUFFIXES)
        or name == "pytorch_model.bin"
    )


def build_model_card(repo_id: str, base_model: str, merged: bool) -> str:
    tags = "text-generation, transformers, peft, lora, clinic-operations, synthetic-data"
    if merged:
        snippet = '''from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "REPLACE_WITH_HF_REPO_ID"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")
messages = [{"role": "user", "content": "Check clinic availability tomorrow morning."}]
inputs = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    enable_thinking=False, return_tensors="pt"
).to(model.device)
output = model.generate(inputs, max_new_tokens=128, do_sample=False)
print(tokenizer.decode(output[0][inputs.shape[-1]:], skip_special_tokens=True))
'''
    else:
        snippet = '''from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model_id = "BASE_MODEL_FROM_MODEL_CARD"
adapter_id = "REPLACE_WITH_HF_REPO_ID"
tokenizer = AutoTokenizer.from_pretrained(adapter_id)
base = AutoModelForCausalLM.from_pretrained(base_model_id, device_map="auto")
model = PeftModel.from_pretrained(base, adapter_id)
messages = [{"role": "user", "content": "Check clinic availability tomorrow morning."}]
inputs = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    enable_thinking=False, return_tensors="pt"
).to(model.device)
output = model.generate(inputs, max_new_tokens=128, do_sample=False)
print(tokenizer.decode(output[0][inputs.shape[-1]:], skip_special_tokens=True))
'''
    tag_lines = "\n".join("  - " + tag for tag in tags.split(", "))
    return f"""---
license: apache-2.0
base_model: {base_model}
tags:
{tag_lines}
pipeline_tag: text-generation
---

# ClinicOS fine-tuned model

A Qwen3-based LoRA fine-tune for ClinicOS, a local-first clinic administration
workflow assistant. It converts administrative requests into concise structured
proposals for controlled tools such as appointment lookup, availability checks,
and appointment scheduling. It is trained with synthetic data.

This model is not for diagnosis, triage, treatment, medication advice, or other
clinical decision-making. Do not connect it to real patient systems.

## Model details

- Repository: {repo_id}
- Base model: {base_model}
- Artifact format: {"merged Transformers model" if merged else "PEFT/LoRA adapter"}
- Expected input: chat messages containing a plain-language administrative request.
- Expected output: a JSON proposal with intent, tool, arguments, and any
  clarification or confirmation requirement. Validate it against the application's
  Pydantic schema before executing an action.

## Minimal inference

Install transformers, accelerate, and {"the appropriate PyTorch build" if merged else "peft"}.

~~~python
{snippet.rstrip()}
~~~

## Safety and limitations

ClinicOS is a software demonstration for synthetic clinic-administration data.
The model can make mistakes. Its output is a proposal, not authorization to
execute an action. Use application-side schema validation, permission checks,
and explicit confirmation for writes. Never use it for clinical decisions.
"""


def merge_adapter(adapter_dir: Path, output_dir: Path) -> str:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    base_model_id = config.get("base_model_name_or_path")
    if not base_model_id:
        raise SystemExit("adapter_config.json is missing base_model_name_or_path.")
    output_dir.mkdir(parents=True, exist_ok=True)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(
        base_model_id, torch_dtype=dtype, device_map="auto", low_cpu_mem_usage=True
    )
    adapter = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    merged = adapter.merge_and_unload()
    merged.save_pretrained(output_dir, safe_serialization=True, max_shard_size="4GB")
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(output_dir)
    return base_model_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish ClinicOS model artifacts to Hugging Face.")
    parser.add_argument(
        "--model-dir", type=Path,
        default=Path("artifacts/clinicos-qwen3-final/adapter"),
        help="Directory containing adapter_config.json and adapter weights.",
    )
    parser.add_argument("--merge", action="store_true", help="Merge LoRA weights into a standalone model.")
    args = parser.parse_args()

    token = os.getenv("HF_TOKEN")
    repo_id = os.getenv("HF_REPO_ID")
    if not token or not repo_id:
        raise SystemExit("Set HF_TOKEN and HF_REPO_ID in your local .env before uploading.")
    source_dir = args.model_dir.resolve()
    if not source_dir.is_dir():
        raise SystemExit(f"Model directory does not exist: {source_dir}")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)

    base_model = os.getenv("CLINICOS_MODEL_ID", "Qwen/Qwen3-1.7B")
    with tempfile.TemporaryDirectory(prefix="clinicos-hf-upload-") as temporary:
        temp_root = Path(temporary)
        upload_source = source_dir
        merged = False
        if args.merge:
            if not (source_dir / "adapter_config.json").exists():
                raise SystemExit("--merge expects a PEFT adapter directory with adapter_config.json.")
            base_model = merge_adapter(source_dir, temp_root / "merged")
            upload_source = temp_root / "merged"
            merged = True

        staging = temp_root / "publish"
        staging.mkdir(parents=True, exist_ok=True)
        copied = []
        for file_path in upload_source.rglob("*"):
            if file_path.is_file() and is_publishable_file(file_path.relative_to(upload_source)):
                relative = file_path.relative_to(upload_source)
                destination = staging / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(file_path, destination)
                copied.append(relative.as_posix())

        if not any(name.endswith((".safetensors", ".bin")) for name in copied):
            raise SystemExit("No model weight files found. Check --model-dir; nothing was uploaded.")
        (staging / "README.md").write_text(
            build_model_card(repo_id, base_model, merged), encoding="utf-8"
        )
        api.upload_folder(
            folder_path=str(staging),
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload ClinicOS fine-tuned model",
            ignore_patterns=["**/checkpoint-*", "**/optimizer*", "**/__pycache__/**", "**/*.log"],
        )

    print(f"Published {len(copied)} model/config/tokenizer files to private repo {repo_id}.")
    print("Model card: README.md")


if __name__ == "__main__":
    main()
