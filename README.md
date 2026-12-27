# ClinicOS — Fine-tuning Qwen3 for Structured Clinic Operations

ClinicOS is an **LLM fine-tuning research and portfolio project**. It investigates whether supervised fine-tuning (SFT) with LoRA can improve a small language model's ability to translate natural-language administrative requests into validated, structured tool proposals.

The clinic interface and FastAPI service are a lightweight demonstration harness for the model. They are not the project's product goal.

**Base model:** `Qwen/Qwen3-1.7B`  
**Adaptation:** LoRA supervised fine-tuning  
**Training data:** Synthetic clinic-administration instruction data  
**Evaluation:** 56 held-out examples, evaluated on both the base model and fine-tuned adapter  
**Model publication:** [Private Hugging Face repository](https://huggingface.co/divanshu-pareek/clinicos-qwen3) (access is restricted)

## Research question

Can a compact Qwen3 model be adapted to reliably identify an administrative intent, select the corresponding tool, extract arguments, and decide when clarification or explicit confirmation is required?

The model is evaluated on structured proposal quality—not on medical knowledge or clinical decision-making.

## Results

The following results were produced by evaluating the base model and the LoRA adapter against the same 56-example test file (`data/generated/test.jsonl`).

| Metric | Base Qwen3-1.7B | LoRA fine-tuned | Difference |
|---|---:|---:|---:|
| Intent accuracy | 100.00% | 98.21% | -1.79 pp |
| Tool accuracy | 100.00% | 98.21% | -1.79 pp |
| Exact argument accuracy | 78.57% (44/56) | **89.29% (50/56)** | **+10.72 pp** |
| Proposal schema validity | 100.00% | 100.00% | Maintained |
| Tool argument validity | 98.21% | 100.00% | +1.79 pp |
| Clarification accuracy | 98.21% | 98.21% | No change |
| Confirmation accuracy | 100.00% | 98.21% | -1.79 pp |

The largest aggregate improvement was exact argument accuracy: six additional examples were fully correct. This is a modest, measurable improvement on this test set—not evidence of universal performance.

### Exact argument accuracy by category

| Category | Base | Fine-tuned |
|---|---:|---:|
| Create appointment | 85.71% | 100.00% |
| Reschedule appointment | 42.86% | 57.14% |
| Cancel appointment | 100.00% | 100.00% |
| List appointments | 100.00% | 100.00% |
| Check availability | 0.00% | 57.14% |
| Find patient | 100.00% | 100.00% |
| Clarification | 100.00% | 100.00% |

Rescheduling remains a weak category. Intent and tool selection were already at ceiling for the base model, and the fine-tuned model regressed slightly on those metrics. See [the experiment report](docs/EXPERIMENT_REPORT.md) for the methodology and caveats.

## Fine-tuning configuration

The recorded training invocation was:

```powershell
python -m scripts.train_lora --epochs 3 --learning-rate 5e-5 --batch-size 1 --gradient-accumulation 8 --max-length 2048 --output-dir artifacts/clinicos-qwen3-final
```

The script defaults to the following LoRA configuration unless overridden:

| Parameter | Value |
|---|---:|
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Epochs | 3 |
| Learning rate | 5e-5 |
| Per-device batch size | 1 |
| Gradient accumulation | 8 |
| Maximum sequence length | 2048 |

The training pipeline validates the generated dataset before training and rejects examples whose supervised JSON target would be truncated. Prompt tokens are masked from the loss; the assistant's structured target is supervised.

## Methodology and reproducibility

- The base and adapter evaluations use the same held-out test file and 56 examples.
- The test split is generated from held-out template groups. It is synthetic and relatively small; it should not be treated as a broad real-world benchmark.
- Both aggregate metrics and category-level metrics are saved by `scripts.evaluate`.
- The evaluation script writes predictions alongside each metrics JSON, enabling error analysis.
- The benchmark numbers are specific to the local hardware and software environment. They are not a cloud-serving or production-throughput claim.

Detailed methodology, results and limitations: [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md).

## Model and inference benchmark

The adapter is published in a private Hugging Face repository:

- Model repository: https://huggingface.co/divanshu-pareek/clinicos-qwen3
- Base model: `Qwen/Qwen3-1.7B`
- Adapter files are kept out of Git; local training artifacts and model snapshots are gitignored.

A five-run local API benchmark on an NVIDIA GeForce RTX 4060 (8 GB) reported:

| Measurement | Result |
|---|---:|
| Median API request latency | 4.765 s |
| Median generated tokens | 65 |
| Median decode throughput | 13.67 tokens/s |
| Separate prompt-prefill probe | 311.4 ms |
| Peak CUDA allocated memory | 3,562 MB |

The prefill probe is a separate diagnostic forward pass, not part of the timed API request. These measurements describe one local setup and are not a base-vs-adapter speed comparison.

## Scope and safety boundaries

- Administrative workflows only: appointment creation, rescheduling, cancellation, appointment listing, provider availability, and patient lookup.
- Synthetic demonstration records only. Do not enter real patient information or protected health information.
- No diagnosis, symptom triage, treatment, or medication recommendations.
- Model output is a proposal. Backend schemas, tool permissions, and explicit confirmation gates remain authoritative for write actions.
- The API and UI are local demonstration infrastructure, not a production clinic system. Do not expose the unauthenticated API publicly or connect it to real clinic systems.

## Run locally (Windows PowerShell)

### 1. Environment

```powershell
cd "$HOME\Desktop\ClinicOS"
.venv\Scripts\Activate.ps1
pip install -r requirements-ml.txt
```

Install frontend dependencies when running the UI:

```powershell
cd frontend
npm install
```

### 2. Configure the model

For local adapter inference, configure `CLINICOS_ADAPTER_PATH` in your local `.env`:

```env
CLINICOS_ADAPTER_PATH=artifacts/clinicos-qwen3-final/adapter
```

For private Hugging Face download/cache, configure `HF_TOKEN`, `HF_REPO_ID=divanshu-pareek/clinicos-qwen3`, and `CLINICOS_MODEL_CACHE_DIR=models`. Keep the token in `.env`; never commit it. First download requires internet access; subsequent launches reuse local snapshots.

### 3. Start the API and UI

Backend:

```powershell
cd "$HOME\Desktop\ClinicOS"
.venv\Scripts\Activate.ps1
python -m scripts.run_api
```

Frontend in a second terminal:

```powershell
cd "$HOME\Desktop\ClinicOS\frontend"
npm run dev
```

Open http://localhost:5173. API docs are at http://127.0.0.1:8000/docs.

### 4. Reproduce evaluation

Validate the dataset:

```powershell
python -m scripts.validate_dataset
```

Evaluate the base model:

```powershell
python -m scripts.evaluate --base-only --output runs/base/metrics.json
```

Evaluate the fine-tuned adapter:

```powershell
python -m scripts.evaluate --adapter artifacts/clinicos-qwen3-final/adapter --output runs/finetuned/metrics.json
```

Train the adapter (requires the training dataset and ML dependencies):

```powershell
python -m scripts.train_lora --epochs 3 --learning-rate 5e-5 --batch-size 1 --gradient-accumulation 8 --max-length 2048 --output-dir artifacts/clinicos-qwen3-final
```

Run the local inference benchmark while the API is running:

```powershell
python -m scripts.benchmark_inference --runs 5
```

Run backend tests:

```powershell
pytest -q
```

Build the frontend:

```powershell
cd frontend
npm run build
```

## Repository layout

- `scripts/generate_dataset.py`: deterministic synthetic SFT data generation and split construction.
- `scripts/validate_dataset.py`: dataset quality gates.
- `scripts/train_lora.py`: LoRA supervised fine-tuning.
- `scripts/evaluate.py`: structured-output evaluation and prediction export.
- `scripts/benchmark_inference.py`: local API latency and GPU-memory benchmark.
- `app/`: prompt construction, model loading, proposal validation and controlled tools.
- `frontend/`: minimal demonstration interface.
- `tests/`: automated tests.
- `docs/EXPERIMENT_REPORT.md`: experiment results and limitations.

## Limitations and next research directions

The held-out evaluation has only 56 examples and uses synthetic, template-based data. Results may overestimate performance on varied real user language. The fine-tuned model's rescheduling accuracy remains limited, and intent/tool/confirmation metrics did not all improve. A stronger follow-up study would use a larger independently authored test set, more paraphrase diversity, repeated training seeds, confidence intervals, and targeted error analysis—without tuning on the test set.

ClinicOS is a fine-tuning experiment with a small inference demo, not a clinical product.
