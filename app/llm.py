import json
import os

from dotenv import load_dotenv

load_dotenv()
from datetime import datetime
from zoneinfo import ZoneInfo

from app.schemas import AgentProposal

SYSTEM_PROMPT = """You are ClinicOS, a clinic-administration tool router.
You do not provide medical advice, diagnosis, triage, or treatment.
Choose only from the supplied tools. Never invent patient records or appointment IDs.
If a required value is missing or ambiguous, set requires_clarification=true,
tool=null, arguments={}, and ask one concise question.
Set requires_confirmation=true for create, reschedule, and cancel operations.
Return exactly one JSON object matching the supplied schema. Do not use markdown.
Relative dates must be resolved against the reference date and timezone supplied.
"""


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
    """Lazy-loaded local Transformers model; importing the API does not load weights."""

    def __init__(self, model_id: str | None = None, adapter_path: str | None = None):
        self.model_id = model_id or os.getenv(
            "CLINICOS_MODEL_ID", "Qwen/Qwen3-1.7B"
        )
        self.adapter_path = adapter_path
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

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            dtype="auto",
            device_map="auto",
            use_kernels=False,
        )
        if self.adapter_path:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError(
                    "PEFT is required to load an adapter. Install requirements-ml.txt."
                ) from exc
            self._model = PeftModel.from_pretrained(self._model, self.adapter_path)
        self._model.eval()

    def propose(self, user_message: str) -> AgentProposal:
        self._load()
        from app.registry import TOOL_CONFIG

        timezone_name = os.getenv("CLINICOS_TIMEZONE", "Asia/Kolkata")
        now = datetime.now(ZoneInfo(timezone_name))
        tool_contracts = {
            name: {
                "arguments": schema.model_json_schema(),
                "requires_confirmation": confirmation,
            }
            for name, (schema, _, confirmation) in TOOL_CONFIG.items()
        }
        system_message = (
            SYSTEM_PROMPT
            + "\nReference date/time: "
            + now.isoformat()
            + "\nTimezone: "
            + timezone_name
            + "\nAvailable tools and argument schemas: "
            + json.dumps(tool_contracts, ensure_ascii=False)
            + "\nRequired output schema: "
            + json.dumps(AgentProposal.model_json_schema(), ensure_ascii=False)
        )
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
