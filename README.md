# ClinicOS

ClinicOS is an AI-assisted clinic operations workspace. It turns natural-language administrative requests into structured tool proposals, validates them in the backend, and requires explicit confirmation before write operations.

**Current state:** fine-tuned local model + FastAPI tool backend + React operations dashboard. This is a local synthetic-data prototype, not a production clinic system.

## Product boundaries

- Administrative workflows only: appointment scheduling, rescheduling, cancellation, patient lookup, and provider availability.
- No diagnosis, symptom triage, treatment, or medication recommendations.
- Synthetic demo records only. Never enter real patient information or protected health information.
- The model proposes actions; backend schemas, tool registry, and confirmation policy remain authoritative.

## Architecture

- `app/`: FastAPI API, model adapter loading, validation, tool registry, SQLite data access, durable confirmation tokens, and audit events.
- `frontend/`: React + TypeScript + Vite clinic operations dashboard.
- `scripts/`: dataset validation, training, and evaluation utilities.
- `tests/`: API, agent, model, and dataset tests.
- `docs/`: security boundaries, engineering roadmap, and fine-tuning methodology.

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

```powershell
cd "$HOME\Desktop\ClinicOS"
.venv\Scripts\Activate.ps1
$env:CLINICOS_ADAPTER_PATH = "artifacts/clinicos-qwen3-final/adapter"
python -m streamlit run ui/streamlit_app.py
```

## API surface

- `GET /health`
- `GET /tools`
- `GET /appointments`
- `GET /patients`
- `GET /doctors`
- `GET /dashboard/summary`
- `GET /audit-events`
- `POST /agent/parse`
- `POST /agent/proposals/validate`
- `POST /tools/execute`

## Tests

```powershell
pytest -q
```

Frontend production build:

```powershell
cd frontend
npm install
npm run build
```

## Model evaluation

The official held-out evaluation report is `runs/final/metrics.json` (generated locally; not committed). Preserve the official test split and report. The dataset contains synthetic examples only. The LoRA adapter was trained locally; do not retrain or alter the held-out test set when reproducing the reported benchmark.

## Current limitations

Authentication, authorization, tenant isolation, PostgreSQL/Alembic, production-grade distributed inference, rate limiting, and deployment hardening are not complete. The dashboard's appointment list and top-level summary now use live SQLite API data; some secondary widgets remain illustrative. The API and audit feed are unauthenticated and intended for local development only. Do not expose this application publicly or connect real clinic systems.

See [docs/SECURITY.md](docs/SECURITY.md) and [docs/ROADMAP.md](docs/ROADMAP.md) before running the project.
