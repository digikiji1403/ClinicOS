# ClinicOS fine-tuning experiment report

## Objective

Measure whether LoRA supervised fine-tuning of Qwen3-1.7B improves extraction of structured administrative tool proposals from synthetic natural-language clinic-operation requests.

The model is expected to produce a proposal containing intent, tool name, arguments, clarification status, confirmation status, and reason. This experiment does not evaluate clinical reasoning.

## Experimental setup

| Item | Configuration |
|---|---|
| Base model | `Qwen/Qwen3-1.7B` |
| Fine-tuning method | LoRA supervised fine-tuning |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Epochs | 3 |
| Learning rate | 5e-5 |
| Per-device batch size | 1 |
| Gradient accumulation | 8 |
| Maximum sequence length | 2048 |
| Evaluation examples | 56 |
| Evaluation file | `data/generated/test.jsonl` |

The training script masks prompt tokens from the loss and supervises the assistant JSON target. It rejects examples when the target would be truncated by the configured maximum sequence length.

## Aggregate results

Base and fine-tuned runs were evaluated on the same 56-example test file.

| Metric | Base | Fine-tuned | Difference |
|---|---:|---:|---:|
| Proposal schema valid rate | 100.00% | 100.00% | 0.00 pp |
| Tool arguments valid rate | 98.21% | 100.00% | +1.79 pp |
| Intent accuracy | 100.00% | 98.21% | -1.79 pp |
| Tool accuracy | 100.00% | 98.21% | -1.79 pp |
| Exact argument accuracy | 78.57% (44/56) | 89.29% (50/56) | **+10.72 pp** |
| Clarification precision | 87.50% | 87.50% | 0.00 pp |
| Clarification recall | 100.00% | 100.00% | 0.00 pp |
| Clarification accuracy | 98.21% | 98.21% | 0.00 pp |
| Confirmation accuracy | 100.00% | 98.21% | -1.79 pp |

Exact argument accuracy improved by 10.72 percentage points, equivalent to six additional fully correct examples out of 56. Relative to the base score, this is approximately a 13.64% increase.

## Exact argument accuracy by category

| Category | Examples | Base | Fine-tuned |
|---|---:|---:|---:|
| Create | 7 | 85.71% | 100.00% |
| Reschedule | 7 | 42.86% | 57.14% |
| Cancel | 7 | 100.00% | 100.00% |
| List | 14 | 100.00% | 100.00% |
| Availability | 7 | 0.00% | 57.14% |
| Find patient | 7 | 100.00% | 100.00% |
| Clarification | 7 | 100.00% | 100.00% |

The strongest category-level gain was availability (0/7 to 4/7). Rescheduling improved from 3/7 to 4/7 but remains a major error category. The base model was already at 100% on several categories, leaving no room for improvement there.

The fine-tuned model's intent, tool, and confirmation accuracy each decreased by one example. These regressions should remain visible in any presentation of the results.

## Inference benchmark

A separate five-run benchmark of the fine-tuned model through the local API on an NVIDIA GeForce RTX 4060 (8 GB) reported:

| Measurement | Result |
|---|---:|
| Median API request latency | 4.765 seconds |
| Median generated tokens | 65 |
| Median decode throughput | 13.67 tokens/second |
| Separate prompt-prefill probe | 311.4 ms |
| Peak CUDA allocated memory | 3,562 MB |

The prompt-prefill measurement is a separate diagnostic forward pass and is not included in the timed request. The API latency includes generation and API overhead. This benchmark is not a controlled base-versus-adapter speed comparison.

## Interpretation

The results support a narrow conclusion: on this synthetic 56-example held-out set, LoRA fine-tuning improved exact argument extraction overall while preserving 100% proposal schema validity and increasing tool-argument validity to 100%. The gain is concentrated in create, reschedule, and availability examples.

The results do not show that every behavior improved. Intent and tool selection were already perfect for the base model and each fell slightly after fine-tuning. Confirmation accuracy also fell slightly. Rescheduling remains weak.

## Limitations

1. **Small test set:** 56 examples produce coarse metric increments; one example changes overall accuracy by about 1.79 percentage points.
2. **Synthetic/template-based data:** Held-out template groups reduce direct template reuse, but the examples still share a synthetic domain, entity vocabulary, and generation process. This is not equivalent to independently collected real-world language.
3. **No repeated seeds:** Only one reported fine-tuning run is represented. Training variance is not measured.
4. **No confidence intervals or significance test:** The observed difference should be treated as preliminary.
5. **No broad distribution claim:** The scores apply only to this test file and these task definitions.
6. **Known weak category:** Rescheduling argument extraction remains at 57.14%.

## Responsible scope

All records are synthetic. The task is limited to clinic administration. The model is not intended for diagnosis, symptom triage, treatment, or medication advice. The UI/API are a local demonstration harness; backend validation and confirmation controls remain authoritative.

## Artifacts

Evaluation commands:

```powershell
python -m scripts.evaluate --base-only --output runs/base/metrics.json
python -m scripts.evaluate --adapter artifacts/clinicos-qwen3-final/adapter --output runs/finetuned/metrics.json
```

Each evaluation writes a metrics JSON file and a corresponding `*_predictions.jsonl` file for error analysis. These local run outputs and model weights are intentionally not committed to the repository.
