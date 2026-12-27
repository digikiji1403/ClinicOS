"""Profile local ClinicOS inference through the running API.

Run the API first, then:
    python -m scripts.benchmark_inference --runs 5
"""
import argparse
import statistics
import time

import httpx


def main():
    parser = argparse.ArgumentParser(description="Profile the running local ClinicOS API.")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--message",
        default="Check Dr. Asha Rao's availability for tomorrow.",
        help="A synthetic administrative request; no real patient data.",
    )
    args = parser.parse_args()
    if args.runs < 1 or args.runs > 30:
        parser.error("--runs must be between 1 and 30")

    with httpx.Client(timeout=180.0) as client:
        started = time.perf_counter()
        warmup = client.post(f"{args.api_url}/agent/warmup")
        warmup.raise_for_status()
        warmup_seconds = time.perf_counter() - started
        model_info = warmup.json()

        profile = client.post(f"{args.api_url}/agent/profile", json={"message": args.message})
        profile.raise_for_status()
        prefill = profile.json()

        samples = []
        generation_rates = []
        token_counts = []
        gpu_peaks = []
        for index in range(args.runs):
            started = time.perf_counter()
            response = client.post(
                f"{args.api_url}/agent/parse/json",
                json={"message": args.message},
            )
            response.raise_for_status()
            elapsed = time.perf_counter() - started
            diagnostics_response = client.get(f"{args.api_url}/agent/diagnostics")
            diagnostics_response.raise_for_status()
            stats = diagnostics_response.json().get("last_inference") or {}
            samples.append(elapsed)
            if stats.get("generation_tokens_per_second") is not None:
                generation_rates.append(stats["generation_tokens_per_second"])
            if stats.get("generated_tokens") is not None:
                token_counts.append(stats["generated_tokens"])
            if stats.get("cuda_peak_memory_mb") is not None:
                gpu_peaks.append(stats["cuda_peak_memory_mb"])
            print(
                f"Run {index + 1:02d}: API {elapsed:.2f}s | "
                f"generation {stats.get('generation_ms', 'n/a')}ms | "
                f"tokens {stats.get('generated_tokens', 'n/a')} | "
                f"decode {stats.get('generation_tokens_per_second', 'n/a')} tok/s"
            )

    median_api_ms = statistics.median(samples) * 1000
    prefill_ms = prefill.get("prefill_ms")
    estimated_decode_ms = max(0.0, median_api_ms - prefill_ms) if prefill_ms is not None else None

    print("\nClinicOS inference profile")
    print(f"Model: {model_info.get('model_id', 'configured local model')}")
    print(f"Adapter: {model_info.get('adapter', 'configured adapter')}")
    print(f"Device: {model_info.get('device', 'auto')}")
    print(f"Warmup (load + first forward): {warmup_seconds:.2f}s")
    print(f"Prompt tokens: {prefill.get('prompt_tokens', 'n/a')}")
    print(f"Standalone prompt prefill: {prefill_ms if prefill_ms is not None else 'n/a'} ms")
    print(f"Prompt prefill throughput: {prefill.get('prefill_tokens_per_second', 'n/a')} tokens/s")
    print(f"Median API request: {median_api_ms:.0f} ms")
    print(
        f"Approx. decode + API overhead after prefill: {estimated_decode_ms:.0f} ms"
        if estimated_decode_ms is not None else "Decode estimate: n/a"
    )
    if generation_rates:
        print(f"Median generation throughput: {statistics.median(generation_rates):.2f} tokens/s")
    if token_counts:
        print(f"Generated tokens (median): {statistics.median(token_counts):.0f}")
    if gpu_peaks:
        print(f"Peak CUDA allocated memory (max run): {max(gpu_peaks):.1f} MB")
    print("\nInterpretation:")
    print("- High prefill time relative to request time points toward prompt/context processing.")
    print("- Low generation tokens/s points toward autoregressive decode as the bottleneck.")
    print("- The prefill probe is a separate extra forward pass; it is diagnostic, not part of timed parse.")
    print("- API latency includes validation, Python overhead, and local HTTP round-trip.")
    print("All requests use the same running API model; no second model is loaded.")


if __name__ == "__main__":
    main()
