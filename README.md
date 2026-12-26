# ClinicOS

ClinicOS is an AI-assisted clinic operations platform. It turns natural-language administrative requests into structured tool proposals, validates them in the backend, and requires explicit confirmation before write operations.

**Current state:** fine-tuned local model + FastAPI tool backend + React operations dashboard (active development).

## Product boundaries

- Administrative workflows only: appointment scheduling, rescheduling, cancellation, patient lookup, and provider availability.
- No diagnosis, symptom triage, treatment, or medication recommendations.
- Synthetic demo records only. Do not enter real patient information or protected health information.
- The model proposes actions; backend schemas, tool registry, and confirmation policy remain authoritative.

## Architecture

- `app/`: FastAPI backend, model adapter loading, validation, tool registry, SQLite prototype storage.
- `frontend/`: React + TypeScript + Vite operations dashboard.
- `scripts/`: dataset validation, training, and evaluation utilities.
- `tests/`: API, agent, model, and dataset tests.
- `docs/`: security, roadmap, and fine-tuning methodology.

The fine-tuned Qwen3-1.7B LoRA adapter is stored locally at `artifacts/clinicos-qwen3-final/adapter` and is intentionally not committed to Git.

## Run locally (Windows PowerShell)

### 1. Backend

```powershell
cd "$HOME\Desktop\ClinicOS"
.venv\Scripts\Activate.ps1
$env:CLINICOS_ADAPTER_PATH = "artifacts/clinicos-qwen3-final/adapter"
$env:CLINICOS_CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
uvicorn app.main:app --reload
```

API docs: http://127.0.0.1:8000/docs

### 2. React frontend

Open a second PowerShell window:

```powershell
cd "$HOME\Desktop\ClinicOS\frontend"
npm install
npm run dev
```

Open http://localhost:5173. The frontend defaults to the local API at `http://127.0.0.1:8000`. To override it, create `frontend/.env.local`:

```env
VITE_API_URL=http://127.0.0.1:8000
```

### 3. Existing Streamlit evaluation UI

The original Streamlit interface remains available for model evaluation and benchmark inspection:

```powershell
cd "$HOME\Desktop\ClinicOS"
.venv\Scripts\Activate.ps1
$env:CLINICOS_ADAPTER_PATH = "artifacts/clinicos-qwen3-final/adapter"
python -m streamlit run ui/streamlit_app.py
```

## Tests

```powershell
pytest -q
```

## Model evaluation

The current held-out evaluation report is `runs/final/metrics.json` (generated locally; not committed). Preserve the official test split and report. The dataset contains synthetic examples only. The LoRA adapter was trained locally; do not retrain or alter the held-out test set when reproducing the reported benchmark.

## Current limitations — do not treat as production-ready

The current backend still uses SQLite and process-local confirmation tokens. Authentication, tenant isolation, durable audit events, production PostgreSQL migrations, distributed inference, rate limiting, observability, and deployment hardening are not complete. The dashboard includes illustrative synthetic overview metrics and sample rows; only AI actions routed through the API are live. The project must not be connected to real clinic systems or PHI.

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md). The next engineering milestones are durable persistence and tenant-aware authorization, auditability, inference concurrency/latency controls, and production deployment foundations.
