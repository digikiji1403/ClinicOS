# ClinicOS

ClinicOS is a fine-tuning research project: a clinic-operations assistant that translates natural-language requests into safe, structured tool calls.

**Current phase:** project specification and fine-tuning plan. The application and training pipeline have not been implemented yet.

## Start here

1. Read [`docs/FINE_TUNING_CONTEXT.md`](docs/FINE_TUNING_CONTEXT.md). It is the project source of truth.
2. Read [`docs/ROADMAP.md`](docs/ROADMAP.md) for the build sequence.
3. Do not add real patient information. All initial data must be synthetic.

## Core principle

The model proposes a structured action. The backend validates permissions, checks business rules, requests confirmation when required, and executes the Python function. The model never writes directly to the database.

## Planned stack

- Python + FastAPI
- SQLite for the first local prototype; PostgreSQL when persistence/deployment needs justify it
- Qwen-family instruct model, exact checkpoint selected after checking available hardware
- Hugging Face Transformers, Datasets, PEFT, TRL
- LoRA / QLoRA supervised fine-tuning
- Streamlit for the demonstration dashboard

## Status

Planning only. No model has been fine-tuned and no performance results are claimed.
