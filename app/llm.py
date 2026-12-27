import json
import os
from threading import Lock
from time import perf_counter
from datetime import datetime
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

load_dotenv()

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
    """A cached, inference-optimized local Transformers model with a PEFT adapter."""

    def __init__(self, model_id: str | None = None, adapter_path: str | None = None):
        self.model_id = model_id or os.getenv("CLINICOS_MODEL_ID", "Qwen/Qwen3-1.7B")
        self.adapter_path = adapter_path or os.getenv("CLINICOS_ADAPTER_PATH")
        self._model = None
        self._tokenizer = None
        self._torch = None
        self._load_lock = Lock()
        self._last_inference_stats = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None


    @property
    def last_inference_stats(self):
        return self._last_inference_stats

    def _sync_device(self, device):
        if getattr(device, "type", None) == "cuda":
            self._torch.cuda.synchronize(device)

    def _encode_messages(self, messages):
        """Render the chat template and tokenize in one pass."""
        return self._tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        )

    def profile_prompt(self, user_message: str) -> dict:
        """Measure prompt prefill separately; this diagnostic adds one forward pass."""
        self._load()
        timezone_name = os.getenv("CLINICOS_TIMEZONE", "Asia/Kolkata")
        now = datetime.now(ZoneInfo(timezone_name))
        messages = [
            {"role": "system", "content": build_system_message(now.isoformat(), timezone_name)},
            {"role": "user", "content": user_message},
        ]
        inputs = self._encode_messages(messages)
        device = self._model.get_input_embeddings().weight.device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        prompt_tokens = int(inputs["input_ids"].shape[1])
        self._sync_device(device)
        started = perf_counter()
        with self._torch.inference_mode():
            self._model(**inputs, use_cache=True)
        self._sync_device(device)
        elapsed_ms = (perf_counter() - started) * 1000
        return {
            "prompt_tokens": prompt_tokens,
            "prefill_ms": round(elapsed_ms, 2),
            "prefill_tokens_per_second": round(prompt_tokens / (elapsed_ms / 1000), 2) if elapsed_ms else None,
            "device": str(device),
            "diagnostic_note": "Standalone prompt forward pass; adds one extra model pass and is not included in normal request latency.",
        }

    def _load(self):
        # Prevent concurrent warmup/parse requests from allocating duplicate model copies.
        with self._load_lock:
            if not self.is_loaded:
                self._load_unlocked()

    def _load_unlocked(self):
        if self.is_loaded:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Local model dependencies are missing. Install requirements-ml.txt."
            ) from exc

        hf_token = os.getenv("HF_TOKEN") or None
        has_cuda = torch.cuda.is_available()
        if has_cuda:
            # The RTX 4060's tensor cores are substantially faster with FP16.
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        dtype = torch.float16 if has_cuda else torch.float32

        tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            token=hf_token,
            use_fast=True,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            device_map="auto",
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
            use_kernels=False,  # Avoid optional Triton/Liger kernels; use standard PyTorch ops.
            token=hf_token,
        )
        if self.adapter_path:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError(
                    "PEFT is required to load an adapter. Install requirements-ml.txt."
                ) from exc
            model = PeftModel.from_pretrained(
                model,
                self.adapter_path,
                token=hf_token,
                is_trainable=False,
            )

        model.eval()
        # KV caching avoids recomputing the entire prompt at every decode step.
        model.config.use_cache = True
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.use_cache = True
            model.generation_config.do_sample = False
            model.generation_config.pad_token_id = tokenizer.pad_token_id
        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model

    def close(self) -> None:
        """Release model references and cached CUDA allocations on shutdown."""
        import gc

        with self._load_lock:
            torch = self._torch
            self._model = None
            self._tokenizer = None
            self._torch = None
            self._last_inference_stats = None
            gc.collect()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def warmup(self) -> dict:
        """Load weights and run a tiny forward pass so the first user request is smoother."""
        self._load()
        torch = self._torch
        timezone_name = os.getenv("CLINICOS_TIMEZONE", "Asia/Kolkata")
        now = datetime.now(ZoneInfo(timezone_name))
        messages = [
            {"role": "system", "content": build_system_message(now.isoformat(), timezone_name)},
            {"role": "user", "content": "Check clinic availability."},
        ]
        inputs = self._encode_messages(messages)
        input_device = self._model.get_input_embeddings().weight.device
        inputs = {key: value.to(input_device) for key, value in inputs.items()}
        # Exercise the actual autoregressive generation path before serving traffic.
        with torch.inference_mode():
            self._model.generate(
                **inputs,
                max_new_tokens=2,
                do_sample=False,
                use_cache=True,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return {
            "status": "ready",
            "model_id": self.model_id,
            "adapter": self.adapter_path or "none",
            "device": str(input_device),
        }

    def prepare_stream(self, user_message: str):
        """Prepare a cancellable Transformers token streamer on the inference worker."""
        self._load()
        from threading import Event
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        timezone_name = os.getenv("CLINICOS_TIMEZONE", "Asia/Kolkata")
        now = datetime.now(ZoneInfo(timezone_name))
        messages = [
            {"role": "system", "content": build_system_message(now.isoformat(), timezone_name)},
            {"role": "user", "content": user_message},
        ]
        inputs = self._encode_messages(messages)
        input_device = self._model.get_input_embeddings().weight.device
        inputs = {key: value.to(input_device) for key, value in inputs.items()}

        stop_event = Event()

        class StopOnRequest(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return stop_event.is_set()

        streamer = TextIteratorStreamer(
            self._tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            timeout=0.25,
        )
        max_new_tokens = min(192, max(32, int(os.getenv("CLINICOS_MAX_NEW_TOKENS", "128"))))
        generation_kwargs = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "use_cache": True,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
            "stopping_criteria": StoppingCriteriaList([StopOnRequest()]),
        }
        return streamer, generation_kwargs, stop_event

    def run_stream(self, streamer, generation_kwargs, stop_event) -> dict:
        """Run generation in the dedicated inference thread; the streamer yields chunks."""
        from time import perf_counter

        device = self._model.get_input_embeddings().weight.device
        self._sync_device(device)
        started = perf_counter()
        try:
            with self._torch.inference_mode():
                self._model.generate(**generation_kwargs)
        except BaseException:
            # Unblock the async consumer if generation fails before streamer.end().
            streamer.end()
            raise
        self._sync_device(device)
        elapsed_ms = (perf_counter() - started) * 1000
        stats = {
            "generation_ms": round(elapsed_ms, 2),
            "device": str(device),
            "stopped": stop_event.is_set(),
        }
        self._last_inference_stats = stats
        return stats

    def validate_stream_output(self, generated_text: str) -> AgentProposal:
        """Validate the complete streamed response using the same strict schema."""
        try:
            return AgentProposal.model_validate(extract_json_object(generated_text))
        except Exception as exc:
            raise ModelOutputError(f"Could not validate model output: {exc}") from exc

    def propose(self, user_message: str) -> AgentProposal:
        self._load()
        timezone_name = os.getenv("CLINICOS_TIMEZONE", "Asia/Kolkata")
        now = datetime.now(ZoneInfo(timezone_name))
        system_message = build_system_message(now.isoformat(), timezone_name)
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ]
        inputs = self._encode_messages(messages)
        input_device = self._model.get_input_embeddings().weight.device
        inputs = {key: value.to(input_device) for key, value in inputs.items()}

        # Structured proposals should be concise; cap accidental oversized overrides.
        max_new_tokens = min(192, max(32, int(os.getenv("CLINICOS_MAX_NEW_TOKENS", "128"))))
        device = self._model.get_input_embeddings().weight.device
        self._sync_device(device)
        if getattr(device, "type", None) == "cuda":
            self._torch.cuda.reset_peak_memory_stats(device)
        generation_started = perf_counter()
        with self._torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )
        self._sync_device(device)
        generation_ms = (perf_counter() - generation_started) * 1000
        generated = output[0, inputs["input_ids"].shape[1]:]
        generated_tokens = int(generated.shape[0])
        stats = {
            "prompt_tokens": int(inputs["input_ids"].shape[1]),
            "generated_tokens": generated_tokens,
            "generation_ms": round(generation_ms, 2),
            "generation_tokens_per_second": round(generated_tokens / (generation_ms / 1000), 2) if generation_ms else None,
            "device": str(device),
        }
        if getattr(device, "type", None) == "cuda":
            stats["cuda_memory_allocated_mb"] = round(self._torch.cuda.memory_allocated(device) / (1024 ** 2), 1)
            stats["cuda_peak_memory_mb"] = round(self._torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        self._last_inference_stats = stats
        decoded = self._tokenizer.decode(generated, skip_special_tokens=True)
        try:
            payload = extract_json_object(decoded)
            return AgentProposal.model_validate(payload)
        except Exception as exc:
            raise ModelOutputError(f"Could not validate model output: {exc}") from exc
