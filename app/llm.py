import json
import os

from dotenv import load_dotenv

load_dotenv()
from datetime import datetime
from zoneinfo import ZoneInfo

from app.prompting import build_system_message
from app.schemas import AgentProposal


class ModelOutputError(ValueError):
    pass


def extract_json_object(text: str) -> dict:
    """Parse one JSON object, tolerating surrounding prose or a markdown fence."""
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ModelOutputError("The model did not return a valid JSON object.")


class LocalHuggingFaceModel:
    """Lazy-loaded Transformers base model with a local or Hugging Face PEFT adapter."""

    def __init__(self, model_id: str | None = None, adapter_path: str | None = None):
        self.model_id = model_id or os.getenv(
            "CLINICOS_MODEL_ID", "Qwen/Qwen3-1.7B"
        )
        self.adapter_path = adapter_path or os.getenv("CLINICOS_ADAPTER_PATH")
        self._model = None
        self._tokenizer = None

    def _load(self):
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Local model dependencies are missing. Install requirements-ml.txt."
            ) from exc

        hf_token = os.getenv("HF_TOKEN") or None
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, token=hf_token)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            dtype="auto",
            device_map="auto",
            use_kernels=False,
            token=hf_token,
        )
        if self.adapter_path:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError(
                    "PEFT is required to load an adapter. Install requirements-ml.txt."
                ) from exc
            self._model = PeftModel.from_pretrained(self._model, self.adapter_path, token=hf_token)
        self._model.eval()

    def propose(self, user_message: str) -> AgentProposal:
        self._load()
        timezone_name = os.getenv("CLINICOS_TIMEZONE", "Asia/Kolkata")
        now = datetime.now(ZoneInfo(timezone_name))
        system_message = build_system_message(now.isoformat(), timezone_name)
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = self._tokenizer(prompt, return_tensors="pt")
        input_device = self._model.get_input_embeddings().weight.device
        inputs = {key: value.to(input_device) for key, value in inputs.items()}

        import torch

        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        generated = output[0, inputs["input_ids"].shape[1]:]
        decoded = self._tokenizer.decode(generated, skip_special_tokens=True)
        try:
            payload = extract_json_object(decoded)
            return AgentProposal.model_validate(payload)
        except Exception as exc:
            raise ModelOutputError(f"Could not validate model output: {exc}") from exc
