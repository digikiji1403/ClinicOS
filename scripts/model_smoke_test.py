"""Download and smoke-test the ClinicOS base model on the local GPU.

Run: python -m scripts.model_smoke_test
This downloads Qwen3-1.7B on first run and performs a short non-thinking generation.
"""
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.llm import LocalHuggingFaceModel


def main():
    model_id = "Qwen/Qwen3-1.7B"
    print(f"Python torch: {torch.__version__}")
    print(f"CUDA: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Run python -m scripts.preflight first.")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Free VRAM before load: {torch.cuda.mem_get_info(0)[0] / 1024**3:.2f} GiB")
    print(f"Loading {model_id}. The first run downloads model weights...")
    started = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
        use_kernels=False,
    )
    model.eval()
    load_seconds = time.perf_counter() - started

    messages = [
        {
            "role": "system",
            "content": (
                "You are a clinic administration assistant. Do not provide medical "
                "advice. Return concise JSON only."
            ),
        },
        {
            "role": "user",
            "content": (
                'Return JSON with keys "intent", "tool", and "requires_confirmation" '
                'for this request: "Show me Dr Sharma appointments tomorrow".'
            ),
        },
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=96,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generation_seconds = time.perf_counter() - started
    answer = tokenizer.decode(
        output[0, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip()

    report = {
        "model": model_id,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "load_seconds": round(load_seconds, 2),
        "generation_seconds": round(generation_seconds, 2),
        "allocated_vram_gb": round(torch.cuda.memory_allocated(0) / 1024**3, 2),
        "reserved_vram_gb": round(torch.cuda.memory_reserved(0) / 1024**3, 2),
        "sample_output": answer,
        "status": "success",
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
