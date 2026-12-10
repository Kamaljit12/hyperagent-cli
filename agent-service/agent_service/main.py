"""
FastAPI entrypoint for the agent service.

Endpoints:
  GET  /health              → liveness check
  POST /agent/analyze       → enqueue Architect agent (202 Accepted)
  POST /agent/execute       → enqueue Coder agent (202 Accepted)
  DELETE /agent/jobs/{id}   → cancel a queued or running job
"""

import uuid
import logging
from contextlib import asynccontextmanager

import litellm
litellm.drop_params = True          # drop unsupported params (e.g. Gemini doesn't accept temperature)
litellm.disable_cost_calc = True    # skip remote pricing fetch — Docker can't reach raw.githubusercontent.com

import redis as redis_lib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from rq import Queue

from .config import settings
from .schemas.requests import AnalyzeRequest, ExecuteRequest
from .routes.config import router as config_router
from .routes.ide import router as ide_router

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.redis = redis_lib.from_url(settings.redis_url, decode_responses=False)
    app.state.queue = Queue("agent-jobs", connection=app.state.redis)
    log.info("Redis connected, queue ready")
    if settings.webhook_hmac_secret == "change-me":
        log.warning("WEBHOOK_HMAC_SECRET is set to the insecure default 'change-me' — set a strong secret in .env")
    if not settings.admin_api_key:
        log.warning("ADMIN_API_KEY is not set — /config/llm endpoints will return 503")
    # Warn on startup if the default LLM profile is missing or has deprecated model names
    from .llm.profile_store import check_profile_health
    check_profile_health()
    yield
    app.state.redis.close()


app = FastAPI(
    title="Agent Service",
    description="Standalone multi-agent code repair microservice",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(config_router)
app.include_router(ide_router)


@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}


@app.post("/agent/analyze", status_code=202)
async def analyze(req: AnalyzeRequest):
    """
    Trigger the Architect agent.
    Clones the repo, investigates the bug, and posts a TechnicalSpec
    to callback_url when done.
    """
    from .agents.architect.graph import run_architect_job
    from .llm.profile_store import get as get_profile

    if req.llm_profile and req.llm_profile != "default" and get_profile(req.llm_profile) is None:
        raise HTTPException(
            status_code=404,
            detail=f"LLM profile '{req.llm_profile}' not found in agent-service. Edit and save the profile in Settings to sync it.",
        )

    job_id = f"analyze-{req.task_id}"
    trace_id = str(uuid.uuid4())

    # Idempotent: if a job for this task_id is already queued/running, skip
    existing = app.state.queue.fetch_job(job_id)
    if existing and existing.get_status() in ("queued", "started"):
        return {"job_id": job_id, "trace_id": trace_id, "status": "already_queued"}

    app.state.queue.enqueue(
        run_architect_job,
        req.model_dump(),
        trace_id,
        job_id=job_id,
        job_timeout=settings.run_max_wallclock_seconds + 60,
    )

    log.info("Enqueued analyze job %s (task=%s)", job_id, req.task_id)
    return {"job_id": job_id, "trace_id": trace_id, "status": "queued"}


@app.post("/agent/execute", status_code=202)
async def execute(req: ExecuteRequest):
    """
    Trigger the Coder agent with an approved TechnicalSpec.
    Creates a branch, applies changes, runs tests, pushes, and
    posts the result to callback_url.
    """
    from .agents.coder.graph import run_coder_job
    from .llm.profile_store import get as get_profile

    if req.llm_profile and req.llm_profile != "default" and get_profile(req.llm_profile) is None:
        raise HTTPException(
            status_code=404,
            detail=f"LLM profile '{req.llm_profile}' not found in agent-service. Edit and save the profile in Settings to sync it.",
        )

    job_id = f"execute-{req.task_id}"
    trace_id = str(uuid.uuid4())

    existing = app.state.queue.fetch_job(job_id)
    if existing and existing.get_status() in ("queued", "started"):
        return {"job_id": job_id, "trace_id": trace_id, "status": "already_queued"}

    app.state.queue.enqueue(
        run_coder_job,
        req.model_dump(),
        trace_id,
        job_id=job_id,
        job_timeout=settings.run_max_wallclock_seconds + 60,
    )

    log.info("Enqueued execute job %s (task=%s)", job_id, req.task_id)
    return {"job_id": job_id, "trace_id": trace_id, "status": "queued"}


@app.delete("/agent/jobs/{job_id}", status_code=200)
async def cancel_job(job_id: str):
    """
    Cancel a queued or running agent job.
    For queued jobs: removes from queue immediately.
    For running jobs: sends a stop request (job will fail on next checkpoint).
    """
    job = app.state.queue.fetch_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")

    status = job.get_status()
    terminal = ("finished", "failed", "canceled", "stopped")
    if status in terminal:
        return {"job_id": job_id, "status": str(status), "message": "Job already in terminal state"}

    try:
        job.cancel()
        log.info("Cancelled job %s (was %s)", job_id, status)
    except Exception as exc:
        log.warning("Could not cancel job %s: %s", job_id, exc)
        raise HTTPException(status_code=500, detail=f"Cancel failed: {exc}") from exc

    return {"job_id": job_id, "status": "canceled", "message": "Job cancelled"}


@app.delete("/agent/checkpoints/{thread_id}", status_code=200)
async def delete_checkpoint_endpoint(thread_id: str):
    """
    Delete all checkpoint data for a thread.
    Called by the bug-tracker API on "Restart from scratch" to force a clean run.
    Thread IDs: "analyze-{task_id}" for spec, "execute-{task_id}" for coder.
    """
    from .checkpointer import delete_checkpoint
    delete_checkpoint(thread_id)
    log.info("Checkpoint deleted for thread '%s'", thread_id)
    return {"thread_id": thread_id, "deleted": True}
