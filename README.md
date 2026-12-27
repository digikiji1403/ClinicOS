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

The fine-tuned Qwen3-1.7B LoRA adapter is stored locally at `artifacts/clinicos-qwen3-final/adapter` and is intentionally not committed to Git. The loader also accepts a Hugging Face adapter repository ID in `CLINICOS_ADAPTER_PATH`. After you publish the adapter, set that variable to your `owner/repository` ID; set `HF_TOKEN` only if the base model or adapter repository is private. Keep tokens in your local `.env` and never commit them.

## Run locally (Windows PowerShell)

### 1. Backend

```powershell
cd "$HOME\Desktop\ClinicOS"
.venv\Scripts\Activate.ps1
$env:CLINICOS_ADAPTER_PATH = "artifacts/clinicos-qwen3-final/adapter"
$env:CLINICOS_HOST = "127.0.0.1"
$env:CLINICOS_CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
python -m scripts.run_api
```

The API launcher binds to `127.0.0.1:8000` by default and refuses non-loopback hosts. A local tunnel should forward to this loopback address; do not bind the API to `0.0.0.0` for convenience. CORS accepts exact localhost origins and explicitly configured HTTPS origins only. For a trusted tunnel-hosted frontend, add its exact origin (for example, `https://your-project.example-tunnel.com`) to `CLINICOS_CORS_ORIGINS`; wildcard entries, plain-HTTP remote origins, paths, and `null` are rejected. CORS is not authentication: the API is still unauthenticated, so do not expose its routes through a public tunnel unless the tunnel provides an authenticated access layer.

The local inference path automatically uses CUDA FP16 when an NVIDIA GPU is available, PyTorch SDPA attention, and per-request KV caching. Chat templates are tokenized directly in one pass. Startup warmup exercises a short autoregressive generation so the first user request does not pay model-load or initial-generation setup costs. Structured proposals default to 128 generated tokens (`CLINICOS_MAX_NEW_TOKENS`), with a hard upper bound of 192; raise the setting only if evaluation shows valid proposals are being truncated. CPU-only systems fall back to FP32.

FastAPI's lifespan initializes the singleton model and loads/warmups the base weights plus LoRA adapter once during application startup. Model loading and all parse/profile/warmup work run on a dedicated single-worker executor, not the async event loop. A semaphore defaults to one in-flight model operation; additional requests wait up to 30 seconds, then receive HTTP 503 with `Retry-After`. Configure `CLINICOS_MAX_CONCURRENT_INFERENCES` and `CLINICOS_INFERENCE_QUEUE_TIMEOUT` only after measuring available memory. Shutdown drains the executor, releases model references, and clears cached CUDA allocations. `CLINICOS_EAGER_LOAD_MODEL=0` is intended for unit tests or special lightweight API-only runs; normal local runs should leave eager loading enabled.

After startup, the optional warmup endpoint reuses the already-loaded model and runs a tiny forward pass:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/agent/warmup
```

The first warmup includes model loading; later requests reuse the same in-memory model. The dashboard also has a **Warm up AI** control and displays inference time for each proposal. The assistant streams generated text over `text/event-stream`; the final `proposal` event is emitted only after the complete output passes backend validation. The **Stop generating** control aborts the browser request, signals the generation stopping criteria, and releases the inference slot only after the worker exits. This reduces avoidable overhead, but generation speed still depends on your GPU, prompt length, and generated token count.

To measure actual latency on your own PC after warmup, open another PowerShell window:

```powershell
cd "$HOME\Desktop\ClinicOS"
.venv\Scripts\Activate.ps1
python -m scripts.benchmark_inference --runs 5
```

The benchmark reports model load/warmup, prompt token count, a separate prompt-prefill timing, generation time, generated token count, decode tokens/second, and peak CUDA memory where available. It uses the same running API model and does not allocate a second copy. The prefill probe intentionally performs one extra forward pass for diagnosis; it is not included in timed parse requests. Compare median values across runs. The prefill-versus-request comparison is an estimate because the normal generation call combines prompt prefill and autoregressive decoding.

The `GET /health` endpoint reports `api_status`, `model_loaded`, and `model_ready`. Model readiness becomes true after the startup warmup (or a successful `POST /agent/warmup` when eager loading is disabled). `GET /request-metrics?limit=100` returns recent method, route, status, request size, latency in milliseconds, and a short prompt fingerprint for agent prompt requests. The fingerprint is a one-way SHA-256 prefix; raw prompts are never written to this metrics table. Use the same prompt repeatedly and compare its fingerprint and latency rows when testing prompt changes. Metrics are stored in the same local SQLite database.

API docs: http://127.0.0.1:8000/docs

### 2. Seed the local demo workspace

Run this before opening the dashboard:

```powershell
cd $HOME\Desktop\ClinicOS
.venv\Scripts\Activate.ps1
python -m scripts.seed_demo_data
```

The deterministic seed creates 220 synthetic patients, 12 providers across specialties, and approximately 900 appointments distributed across the previous 45 days and next 60 days. It is idempotent: running it again does not duplicate records. To deliberately replace all local patient, provider, and appointment rows before reseeding, use `python -m scripts.seed_demo_data --reset-demo-data` (this deletes those local rows).

### 3. React frontend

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

### 4. Existing Streamlit evaluation UI

```powershell
cd "$HOME\Desktop\ClinicOS"
.venv\Scripts\Activate.ps1
$env:CLINICOS_ADAPTER_PATH = "artifacts/clinicos-qwen3-final/adapter"
python -m streamlit run ui/streamlit_app.py
```

## API surface

- `GET /health` (API liveness and model loaded/ready state)
- `GET /request-metrics` (local request latency and prompt-fingerprint history)
- `GET /tools`
- `GET /appointments`
- `GET /patients`
- `GET /doctors`
- `GET /dashboard/summary`
- `GET /audit-events`
- `POST /agent/warmup` (load and warm the local model before a demo)
- `POST /agent/parse` (SSE token stream; the dashboard uses this endpoint and can cancel generation)
- `POST /agent/parse/json` (non-streaming JSON compatibility endpoint)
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

Authentication, authorization, tenant isolation, PostgreSQL/Alembic, production-grade distributed inference, rate limiting, and deployment hardening are not complete. The React dashboard reads its schedule and top-level counts from the local SQLite database. Assistant proposals and execution results are rendered as readable field summaries rather than raw JSON. The seeded dataset is synthetic and intended for local workflow testing. The API and audit feed are unauthenticated and intended for local development only. Do not expose this application publicly or connect real clinic systems.

See [docs/SECURITY.md](docs/SECURITY.md) and [docs/ROADMAP.md](docs/ROADMAP.md) before running the project.


## Publish the fine-tuned model to Hugging Face

The training script saves the LoRA adapter and tokenizer under
`artifacts/clinicos-qwen3-final/adapter`. Model artifacts are intentionally
excluded from Git. Copy `.env.example` to `.env`, then set a Hugging Face
write token and your private model repository ID:

```env
HF_TOKEN=your_new_hugging_face_token
HF_REPO_ID=your-username/clinicos-qwen3
```

Install the ML dependencies and publish the adapter:

```powershell
pip install -r requirements-ml.txt
python -m scripts.push_to_hf
```

To publish a standalone merged Transformers model instead (requires enough RAM,
VRAM, and disk space for the full base model):

```powershell
python -m scripts.push_to_hf --merge
```

The publisher creates a private model repository, uploads only model weights,
configuration and tokenizer assets, and generates a model card. It deliberately
excludes checkpoints, optimizer states, logs, and Python caches.

For private-repository inference, set `HF_TOKEN` and `HF_REPO_ID` in the
local `.env`. At API startup ClinicOS downloads the private adapter snapshot
and its base model into the gitignored `models/` directory before warmup.
Subsequent launches reuse those local snapshots; inference uses local paths and
does not need to fetch model files again. The first download still requires an
internet connection. Keep `.env` private and never commit tokens.
