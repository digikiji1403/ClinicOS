"""Measure ClinicOS warmup and steady-state latency through the running local API.

Run the API first, then:
    python -m scripts.benchmark_inference --runs 5
"""
import argparse
import statistics
import time

import httpx


def main():
    parser = argparse.ArgumentParser(description="Benchmark the running local ClinicOS API.")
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

        samples = []
        for index in range(args.runs):
            started = time.perf_counter()
            response = client.post(
                f"{args.api_url}/agent/parse",
                json={"message": args.message},
            )
            response.raise_for_status()
            proposal = response.json()
            elapsed = time.perf_counter() - started
            samples.append(elapsed)
            print(f"Run {index + 1:02d}: {elapsed:.2f}s | intent={proposal.get('intent', 'unknown')}")

    print("\nClinicOS local API benchmark")
    print(f"Model: {model_info.get('model_id', 'configured local model')}")
    print(f"Adapter: {model_info.get('adapter', 'configured adapter')}")
    print(f"Device: {model_info.get('device', 'auto')}")
    print(f"Warmup (load + first forward): {warmup_seconds:.2f}s")
    print(f"Steady-state mean: {statistics.mean(samples):.2f}s")
    print(f"Steady-state median: {statistics.median(samples):.2f}s")
    print(f"Fastest: {min(samples):.2f}s | Slowest: {max(samples):.2f}s")
    print("Warmup and timed requests use the same running API process and model instance.")


if __name__ == "__main__":
    main()
