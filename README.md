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

Generate a synthetic dataset:

```powershell
python -m scripts.generate_dataset --examples 600
```

Install the model dependencies after installing a PyTorch build appropriate for your machine (see [PyTorch installation](https://pytorch.org/get-started/locally/)):

```powershell
python -m pip install -r requirements-ml.txt
```

The default local checkpoint is [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache-2.0). First model load downloads weights from Hugging Face. Override it with `CLINICOS_MODEL_ID` if needed. The `POST /agent/parse` endpoint returns a validated proposal and does not execute tools. Create, reschedule, and cancel calls require a server-issued confirmation token bound to the exact action.

Run the API and dataset tests:

```powershell
pytest -q
```

Evaluate the model against the generated test split:

```powershell
python -m scripts.evaluate
```

## Status

Backend and baseline pipeline code are committed. Run the test suite and generate real evaluation results locally before making performance claims. No fine-tuning run has been completed yet. Authentication/authorization and durable audit logging are not implemented; this is a local synthetic-data prototype only.
