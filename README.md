# ClinicOS

ClinicOS is a fine-tuning research project: a clinic-operations assistant that translates natural-language requests into safe, structured tool calls.

**Current phase:** backend foundation and baseline AI pipeline are under active development.

## Start here

1. Read [`docs/FINE_TUNING_CONTEXT.md`](docs/FINE_TUNING_CONTEXT.md). It is the project source of truth.
2. Read [`docs/ROADMAP.md`](docs/ROADMAP.md) for the build sequence.
3. Read [`docs/SECURITY.md`](docs/SECURITY.md) before running or extending the prototype.
4. Do not add real patient information. All initial data must be synthetic.

## Core principle

The model proposes a structured action. The backend validates permissions, checks business rules, requests confirmation when required, and executes the Python function. The model never writes directly to the database.

## Planned stack

- Python + FastAPI
- SQLite for the first local prototype; PostgreSQL when persistence/deployment needs justify it
- Qwen3-1.7B instruct model (provisional; validate memory and baseline performance locally)
- Hugging Face Transformers, Datasets, PEFT, TRL
- LoRA / QLoRA supervised fine-tuning
- Streamlit for the demonstration dashboard

## Local setup

Clone the repository, enter its folder, then create an environment and install the API dependencies:

```powershell
git clone https://github.com/digikiji1403/ClinicOS.git
cd ClinicOS
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

Run the demo UI in a second PowerShell window:

```powershell
python -m pip install -r requirements-ui.txt
streamlit run ui/streamlit_app.py
```

The UI sends requests to the local API, shows the model proposal, and requires a separate confirmation click before write operations.

Generate a synthetic dataset and run its automated quality gate:

```powershell
python -m scripts.generate_dataset --examples 600
python -m scripts.validate_dataset
```

The quality gate validates JSONL records, Pydantic tool arguments, confirmation policy, category/tool mapping, duplicate prompts, and group leakage. It writes `runs/data_quality/report.json`.

Check local ML readiness:

```powershell
python -m scripts.preflight
```

Install a PyTorch build matching the installed NVIDIA driver and Windows/CUDA environment using the [official PyTorch selector](https://pytorch.org/get-started/locally/). Then install the remaining model dependencies:

```powershell
python -m pip install -r requirements-ml.txt
python -m scripts.preflight
```

The preflight reports Python/package versions, CUDA availability, detected GPU and VRAM, and a recommended next step. It does not download model weights.

The default local checkpoint is [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache-2.0). First model load downloads weights from Hugging Face. Override it with `CLINICOS_MODEL_ID` if needed. The `POST /agent/parse` endpoint returns a validated proposal and does not execute tools. Create, reschedule, and cancel calls require a server-issued confirmation token bound to the exact action.

Run the API and dataset tests:

```powershell
pytest -q
```

Evaluate the base model against the generated held-out test split:

```powershell
python -m scripts.evaluate --output runs/baseline/metrics.json
```

This writes aggregate metrics to `runs/baseline/metrics.json` and per-example expected/predicted outputs to `runs/baseline/metrics_predictions.jsonl`. Preserve this baseline before training.

After a training run completes, evaluate the adapter on the exact same held-out split:

```powershell
python -m scripts.evaluate --adapter artifacts/clinicos-qwen3-lora/adapter --output runs/finetuned/metrics.json
```

The Streamlit UI reads both reports and shows base-vs-fine-tuned metrics, category breakdowns, model metadata, and output failures when those files exist.

Start a standard LoRA run after installing the ML dependencies and verifying that the model fits your GPU:

```powershell
python -m scripts.train_lora --dry-run
python -m scripts.train_lora
```

The default training path is standard LoRA. `--load-in-4bit` is reserved for a supported Linux/WSL2 bitsandbytes environment; native Windows exits with a clear explanation rather than silently attempting an unsupported setup. Training serializes the existing chat messages plus the structured target and masks the prompt tokens so loss is applied to assistant output only. Run metadata is saved under `artifacts/`.

## Status

Backend and baseline pipeline code are committed. Run the test suite and generate real evaluation results locally before making performance claims. No fine-tuning run has been completed yet. Authentication/authorization and durable audit logging are not implemented; this is a local synthetic-data prototype only.
