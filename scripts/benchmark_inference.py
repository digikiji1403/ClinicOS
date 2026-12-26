"""Measure local ClinicOS model warmup and steady-state proposal latency.

Run from the repository root:
    python -m scripts.benchmark_inference --runs 5
"""
import argparse
import statistics
import time

from app.main import get_local_model


def main():
    parser = argparse.ArgumentParser(description="Benchmark local ClinicOS inference latency.")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--message",
        default="Check Dr. Asha Rao's availability for tomorrow.",
        help="A synthetic administrative request; no real patient data.",
    )
    args = parser.parse_args()
    if args.runs < 1 or args.runs > 30:
        parser.error("--runs must be between 1 and 30")

    model = get_local_model()
    started = time.perf_counter()
    model.warmup()
    warmup_seconds = time.perf_counter() - started

    samples = []
    for index in range(args.runs):
        started = time.perf_counter()
        proposal = model.propose(args.message)
        elapsed = time.perf_counter() - started
        samples.append(elapsed)
        print(f"Run {index + 1:02d}: {elapsed:.2f}s | intent={proposal.intent}")

    ordered = sorted(samples)
    median = statistics.median(ordered)
    print("\nClinicOS local inference benchmark")
    print(f"Model: {model.model_id}")
    print(f"Adapter: {model.adapter_path or 'none'}")
    print(f"Warmup (load + first forward): {warmup_seconds:.2f}s")
    print(f"Steady-state mean: {statistics.mean(samples):.2f}s")
    print(f"Steady-state median: {median:.2f}s")
    print(f"Fastest: {min(samples):.2f}s | Slowest: {max(samples):.2f}s")
    print("Note: warmup time includes model loading on the first run.")


if __name__ == "__main__":
    main()
