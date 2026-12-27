from contextlib import asynccontextmanager
import asyncio
import json
from queue import Empty
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
import secrets
from datetime import date
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from app.database import (
    consume_confirmation,
    create_confirmation,
    init_db,
    get_connection,
    list_audit_events,
    record_audit_event,
    list_request_metrics,
)
from app.schemas import (
    AgentMessageRequest,
    AgentProposal,
    ToolExecutionRequest,
    ToolExecutionResponse,
)
from app.registry import TOOL_CONFIG
from app.tools import ToolError
from app.request_metrics import RequestMetricsMiddleware


def _prepare_huggingface_model_cache() -> None:
    """Download the private ClinicOS artifact and its base model before warmup."""
    from dotenv import load_dotenv
    load_dotenv()
    repo_id = os.getenv("HF_REPO_ID", "").strip()
    if not repo_id:
        return

    from pathlib import Path
    from huggingface_hub import snapshot_download

    token = os.getenv("HF_TOKEN") or None
    safe_repo_name = repo_id.replace("/", "--")
    model_root = Path(os.getenv("CLINICOS_MODEL_CACHE_DIR", "models")).resolve()
    repo_dir = model_root / safe_repo_name
    repo_dir.mkdir(parents=True, exist_ok=True)

    repo_marker = repo_dir / ".snapshot_complete"
    if not repo_marker.exists():
        snapshot_download(repo_id=repo_id, repo_type="model", local_dir=str(repo_dir), token=token)
        repo_marker.touch()

    adapter_config_path = repo_dir / "adapter_config.json"
    if adapter_config_path.exists():
        adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
        base_model_id = adapter_config.get("base_model_name_or_path") or os.getenv(
            "CLINICOS_MODEL_ID", "Qwen/Qwen3-1.7B"
        )
        base_dir = model_root / "base-model"
        base_marker = base_dir / ".snapshot_complete"
        if not base_marker.exists():
            snapshot_download(repo_id=base_model_id, repo_type="model", local_dir=str(base_dir), token=token)
            base_marker.touch()
        os.environ["CLINICOS_MODEL_ID"] = str(base_dir)
        os.environ["CLINICOS_ADAPTER_PATH"] = str(repo_dir)
    elif (repo_dir / "config.json").exists():
        os.environ["CLINICOS_MODEL_ID"] = str(repo_dir)
        os.environ.pop("CLINICOS_ADAPTER_PATH", None)
    else:
        raise RuntimeError(
            f"Hugging Face repository {repo_id!r} has neither config.json nor adapter_config.json."
        )


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Initialize shared resources once and release them after requests drain."""
    init_db()
    from app.llm import LocalHuggingFaceModel

    # Resolve the private model snapshot before constructing/warming the model.
    await asyncio.to_thread(_prepare_huggingface_model_cache)

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clinicos-inference")
    application.state.inference_executor = executor
    application.state.inference_semaphore = asyncio.Semaphore(
        max(1, int(os.getenv("CLINICOS_MAX_CONCURRENT_INFERENCES", "1")))
    )
    application.state.inference_timeout = max(
        1.0, float(os.getenv("CLINICOS_INFERENCE_QUEUE_TIMEOUT", "30"))
    )
    application.state.model_ready = False

    global _local_model
    if _local_model is None:
        _local_model = LocalHuggingFaceModel()
    model = _local_model

    try:
        eager_load = os.getenv("CLINICOS_EAGER_LOAD_MODEL", "1").strip().lower()
        if eager_load not in {"0", "false", "no"}:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(executor, model.warmup)
            application.state.model_ready = bool(model.is_loaded)
        yield
    finally:
        try:
            close_model = getattr(model, "close", None)
            if getattr(model, "is_loaded", False) and callable(close_model):
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(executor, close_model)
        finally:
            await asyncio.to_thread(executor.shutdown, wait=True, cancel_futures=False)
            application.state.inference_executor = None
            application.state.inference_semaphore = None


app = FastAPI(
    title="ClinicOS API",
    version="0.3.0",
    description="A safe, tool-using clinic operations assistant prototype.",
    lifespan=lifespan,
)

_default_origins = (
    "http://localhost:5173,http://127.0.0.1:5173,"
    "http://localhost:4173,http://127.0.0.1:4173"
)


def _validated_cors_origins(raw_origins: str) -> list[str]:
    """Accept exact loopback origins or explicitly trusted HTTPS origins only."""
    origins = []
    for raw_origin in raw_origins.split(","):
        origin = raw_origin.strip().rstrip("/")
        if not origin:
            continue
        if origin == "*" or origin == "null":
            raise RuntimeError("CORS requires exact origins; wildcard and null origins are forbidden.")
        parsed = urlsplit(origin)
        if not parsed.scheme or not parsed.hostname or parsed.username or parsed.password:
            raise RuntimeError(f"Invalid CORS origin: {raw_origin!r}")
        if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
            raise RuntimeError(f"CORS entries must be origins only, without paths: {raw_origin!r}")
        hostname = parsed.hostname.lower()
        is_loopback = hostname in {"localhost", "127.0.0.1", "::1"}
        if is_loopback:
            if parsed.scheme not in {"http", "https"}:
                raise RuntimeError("Local CORS origins must use HTTP or HTTPS.")
        elif parsed.scheme != "https":
            raise RuntimeError("Non-local trusted CORS origins must use HTTPS.")
        if origin not in origins:
            origins.append(origin)
    return origins


_allowed_origins = _validated_cors_origins(
    os.getenv("CLINICOS_CORS_ORIGINS", _default_origins)
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)
app.add_middleware(RequestMetricsMiddleware)


@app.get("/health")
def health():
    model_loaded = bool(_local_model and _local_model.is_loaded)
    model_ready = bool(getattr(app.state, "model_ready", False) and model_loaded)
    return {
        "status": "ok",
        "api_status": "ok",
        "readiness": "ready" if model_ready else "not_ready",
        "service": "ClinicOS API",
        "version": "0.3.0",
        "model_loaded": model_loaded,
        "model_ready": model_ready,
    }


@app.get("/request-metrics")
def get_request_metrics(limit: int = Query(default=100, ge=1, le=500)):
    """Local benchmark telemetry; prompt text is never stored or returned."""
    return {"data": list_request_metrics(limit)}


@app.get("/tools")
def get_tools():
    return {
        name: {
            "arguments_schema": schema.model_json_schema(),
            "requires_confirmation": requires_confirmation,
        }
        for name, (schema, _, requires_confirmation) in TOOL_CONFIG.items()
    }


@app.get("/appointments")
def get_appointments(
    appointment_date: date | None = None,
    patient_name: str | None = Query(default=None, max_length=100),
    doctor_name: str | None = Query(default=None, max_length=100),
):
    """Read-only appointment listing for the local synthetic-data workspace."""
    from app.schemas import ListAppointmentsArgs
    from app.tools import list_appointments

    args = ListAppointmentsArgs(
        appointment_date=appointment_date,
        patient_name=patient_name,
        doctor_name=doctor_name,
    )
    return {"data": list_appointments(args)}


@app.get("/patients")
def get_patients(q: str | None = Query(default=None, max_length=100)):
    with get_connection() as conn:
        if q:
            rows = conn.execute(
                "SELECT id, name FROM patients WHERE name LIKE ? ORDER BY name LIMIT 100",
                (f"%{q.strip()}%",),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, name FROM patients ORDER BY name LIMIT 100"
            ).fetchall()
    return {"data": [dict(row) for row in rows]}


@app.get("/doctors")
def get_doctors():
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, name, specialty FROM doctors ORDER BY name"
        ).fetchall()
    return {"data": [dict(row) for row in rows]}


@app.get("/dashboard/summary")
def get_dashboard_summary():
    today = date.today().isoformat()
    with get_connection() as conn:
        appointments_today = conn.execute(
            """SELECT COUNT(*) AS total FROM appointments
               WHERE appointment_date = ? AND status = 'scheduled'""",
            (today,),
        ).fetchone()["total"]
        patients_total = conn.execute("SELECT COUNT(*) AS total FROM patients").fetchone()["total"]
        doctors_total = conn.execute("SELECT COUNT(*) AS total FROM doctors").fetchone()["total"]
        upcoming_total = conn.execute(
            """SELECT COUNT(*) AS total FROM appointments
               WHERE appointment_date >= ? AND status = 'scheduled'""",
            (today,),
        ).fetchone()["total"]
    return {
        "appointments_today": appointments_today,
        "patients_total": patients_total,
        "doctors_total": doctors_total,
        "upcoming_appointments": upcoming_total,
        "as_of": today,
        "source": "synthetic_local_database",
    }


@app.get("/audit-events")
def get_audit_events(limit: int = Query(default=50, ge=1, le=200)):
    """Local-demo audit feed. Authentication/tenant scoping is not implemented yet."""
    return {"data": list_audit_events(limit)}


async def _run_inference(request: Request, function, *args):
    """Run model work on the bounded worker and apply async queue backpressure."""
    semaphore = request.app.state.inference_semaphore
    try:
        await asyncio.wait_for(
            semaphore.acquire(),
            timeout=request.app.state.inference_timeout,
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=503,
            detail="The local model is busy. Please retry shortly.",
            headers={"Retry-After": "2"},
        ) from exc

    try:
        loop = asyncio.get_running_loop()
        worker_future = loop.run_in_executor(
            request.app.state.inference_executor,
            partial(function, *args),
        )
        try:
            return await asyncio.shield(worker_future)
        except asyncio.CancelledError:
            # Cancelling the HTTP task does not stop a running CUDA kernel.
            # Keep the semaphore until the worker really finishes.
            try:
                await asyncio.shield(worker_future)
            finally:
                raise
    finally:
        semaphore.release()


@app.post("/agent/parse")
async def parse_agent_message_stream(request: AgentMessageRequest, http_request: Request):
    """Stream model text as SSE and emit a validated proposal as the final event."""
    from app.agent import validate_agent_proposal

    semaphore = http_request.app.state.inference_semaphore
    try:
        await asyncio.wait_for(
            semaphore.acquire(),
            timeout=http_request.app.state.inference_timeout,
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=503,
            detail="The local model is busy. Please retry shortly.",
            headers={"Retry-After": "2"},
        ) from exc

    loop = asyncio.get_running_loop()
    worker_future = None
    stop_event = None
    try:
        model = get_local_model()
        streamer, generation_kwargs, stop_event = await loop.run_in_executor(
            http_request.app.state.inference_executor,
            partial(model.prepare_stream, request.message),
        )
        worker_future = loop.run_in_executor(
            http_request.app.state.inference_executor,
            partial(model.run_stream, streamer, generation_kwargs, stop_event),
        )
    except RuntimeError as exc:
        semaphore.release()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception:
        semaphore.release()
        raise

    async def event_stream():
        generated_text = ""
        worker_finished = False

        def next_stream_chunk():
            try:
                return True, next(streamer)
            except StopIteration:
                return False, None

        try:
            while True:
                if await http_request.is_disconnected():
                    stop_event.set()
                    break
                try:
                    has_chunk, chunk = await asyncio.to_thread(next_stream_chunk)
                except Empty:
                    if worker_future.done():
                        # Surface generation exceptions before trying to read again.
                        await asyncio.shield(worker_future)
                    continue
                if not has_chunk:
                    break
                if chunk:
                    generated_text += chunk
                    yield (
                        "event: token\n"
                        f"data: {json.dumps({'text': chunk}, ensure_ascii=False)}\n\n"
                    )

            stats = await asyncio.shield(worker_future)
            worker_finished = True
            if not stop_event.is_set():
                proposal = validate_agent_proposal(model.validate_stream_output(generated_text))
                record_audit_event(
                    "proposal_created", proposal.tool, "success",
                    {"intent": proposal.intent, "requires_confirmation": proposal.requires_confirmation},
                )
                yield f"event: proposal\ndata: {proposal.model_dump_json()}\n\n"
            else:
                yield "event: stopped\ndata: {}\n\n"
            yield f"event: stats\ndata: {json.dumps(stats)}\n\n"
            yield "event: done\ndata: {}\n\n"
        except asyncio.CancelledError:
            stop_event.set()
            raise
        except Exception as exc:
            record_audit_event(
                "proposal_created", None, "error",
                {"error_type": type(exc).__name__},
            )
            yield f"event: error\ndata: {json.dumps({'detail': str(exc)})}\n\n"
        finally:
            if not worker_finished:
                stop_event.set()
            # A cancelled request must not release the GPU slot while generate() is
            # still executing in the worker thread.
            try:
                await asyncio.shield(worker_future)
            except Exception:
                pass
            semaphore.release()

    from fastapi.responses import StreamingResponse

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/agent/parse/json", response_model=AgentProposal)
async def parse_agent_message(request: AgentMessageRequest, http_request: Request):
    from app.agent import validate_agent_proposal
    from app.llm import ModelOutputError

    try:
        proposal = await _run_inference(
            http_request, get_local_model().propose, request.message
        )
        validated = validate_agent_proposal(proposal)
        record_audit_event(
            "proposal_created", validated.tool, "success",
            {"intent": validated.intent, "requires_confirmation": validated.requires_confirmation},
        )
        return validated
    except (ModelOutputError, RuntimeError) as exc:
        record_audit_event("proposal_created", None, "error", {"error_type": type(exc).__name__})
        raise HTTPException(status_code=503, detail=str(exc)) from exc


_local_model = None


def get_local_model():
    """Return the process-wide model instance created during lifespan startup."""
    if _local_model is None:
        raise RuntimeError("The local model was not initialized during application startup.")
    return _local_model


@app.post("/agent/profile")
async def profile_agent_prompt(request: AgentMessageRequest, http_request: Request):
    """Run a diagnostic prompt pass on the bounded inference worker."""
    try:
        return await _run_inference(
            http_request, get_local_model().profile_prompt, request.message
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/agent/diagnostics")
def get_agent_diagnostics():
    model = _local_model
    return {
        "model_loaded": bool(model and model.is_loaded),
        "last_inference": model.last_inference_stats if model and model.is_loaded else None,
    }


@app.post("/agent/warmup")
async def warmup_agent(http_request: Request):
    """Warm the initialized model without blocking the event loop."""
    try:
        result = await _run_inference(http_request, get_local_model().warmup)
        http_request.app.state.model_ready = bool(get_local_model().is_loaded)
        return result
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/agent/proposals/validate", response_model=AgentProposal)
def validate_proposal(proposal: AgentProposal):
    from app.agent import validate_agent_proposal
    validated = validate_agent_proposal(proposal)
    record_audit_event("proposal_validated", validated.tool, "success", {"intent": validated.intent})
    return validated


@app.post("/tools/execute", response_model=ToolExecutionResponse)
def execute_tool(request: ToolExecutionRequest):
    schema, function, requires_confirmation = TOOL_CONFIG[request.tool]
    try:
        args = schema.model_validate(request.arguments)
    except ValidationError as exc:
        record_audit_event("tool_validation", request.tool, "rejected")
        return ToolExecutionResponse(status="error", tool=request.tool, message=str(exc))

    canonical_arguments = args.model_dump(mode="json")
    if requires_confirmation:
        if request.confirmation_token is None:
            token = secrets.token_urlsafe(32)
            create_confirmation(token, request.tool, canonical_arguments)
            record_audit_event("confirmation_issued", request.tool, "pending")
            return ToolExecutionResponse(
                status="confirmation_required",
                tool=request.tool,
                confirmation_token=token,
                message="Review the action and submit this token to confirm within five minutes.",
            )
        if not consume_confirmation(request.confirmation_token, request.tool, canonical_arguments):
            record_audit_event("confirmation_consumed", request.tool, "rejected")
            return ToolExecutionResponse(
                status="error",
                tool=request.tool,
                message="Confirmation token is invalid, expired, already used, or does not match this action.",
            )
    elif request.confirmation_token is not None:
        return ToolExecutionResponse(
            status="error",
            tool=request.tool,
            message="This read-only tool does not accept a confirmation token.",
        )

    try:
        result = function(args)
        record_audit_event("tool_executed", request.tool, "success")
        return ToolExecutionResponse(status="success", tool=request.tool, result=result)
    except ToolError as exc:
        record_audit_event("tool_executed", request.tool, "error", {"error": str(exc)})
        return ToolExecutionResponse(status="error", tool=request.tool, message=str(exc))
