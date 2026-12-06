"""
LLM configuration endpoints.

All routes require the X-Admin-Key header matching ADMIN_API_KEY in .env.

POST   /config/llm              → create or update a profile
GET    /config/llm              → list all profiles (keys masked)
GET    /config/llm/{profile}    → get one profile (keys masked)
DELETE /config/llm/{profile}    → delete a profile
POST   /config/llm/test         → test a model/key combo before saving
"""

import hmac
import logging
from typing import Annotated

import litellm
from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel

from ..config import settings
from ..llm.router import docker_safe_api_base
from ..llm.profile_store import (
    BudgetConfig,
    LLMProfile,
    RoleConfig,
    delete,
    get,
    list_profiles,
    save,
)

log = logging.getLogger(__name__)
router = APIRouter(prefix="/config/llm", tags=["config"])


# ── Admin auth dependency ──────────────────────────────────────────────────────

async def require_admin(x_admin_key: Annotated[str, Header()]) -> None:
    if not settings.admin_api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ADMIN_API_KEY is not set on this server.",
        )
    if not hmac.compare_digest(x_admin_key, settings.admin_api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid admin key.",
        )


# ── Request / response models ─────────────────────────────────────────────────

class RoleConfigIn(BaseModel):
    provider: str
    model: str
    api_key: str = ""
    api_base: str = ""
    fallbacks: list["RoleConfigIn"] = []


class UpsertProfileRequest(BaseModel):
    profile: str
    roles: dict[str, RoleConfigIn]   # ARCHITECT | CODER | SELF_CORRECT | EMBEDDER
    budget: BudgetConfig = BudgetConfig()


class TestModelRequest(BaseModel):
    provider: str
    model: str
    api_key: str = ""
    api_base: str = ""
    prompt: str = "Reply with the single word: OK"
    is_embedding: bool = False  # True → use aembedding() instead of acompletion()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_role_config(r: RoleConfigIn) -> RoleConfig:
    return RoleConfig(
        provider=r.provider,
        model=r.model,
        api_key=r.api_key,
        api_base=r.api_base,
        fallbacks=[_to_role_config(f) for f in r.fallbacks],
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post("", status_code=201, dependencies=[Depends(require_admin)])
async def upsert_profile(body: UpsertProfileRequest):
    """
    Create or update an LLM profile.

    Example body:
    {
      "profile": "my-setup",
      "roles": {
        "ARCHITECT":    { "provider": "gemini",    "model": "<model-name>",  "api_key": "<api-key>" },
        "CODER":        { "provider": "gemini",    "model": "<model-name>",  "api_key": "<api-key>" },
        "SELF_CORRECT": { "provider": "gemini",    "model": "<model-name>",  "api_key": "<api-key>" },
        "EMBEDDER":     { "provider": "ollama",    "model": "<model-name>",  "api_base": "http://host:11434" }
      },
      "budget": { "max_tokens": 1500000, "max_usd": 5.0, "max_retries": 3 }
    }
    """
    existing = get(body.profile)

    profile = LLMProfile(
        profile=body.profile,
        roles={role: _to_role_config(cfg) for role, cfg in body.roles.items()},
        budget=body.budget,
        created_at=existing.created_at if existing else "",
    )
    saved = save(profile)
    return saved.masked()


@router.get("", dependencies=[Depends(require_admin)])
async def list_all_profiles():
    """List all profile names and their role/model bindings (keys masked)."""
    names = list_profiles()
    profiles = []
    for name in names:
        p = get(name)
        if p:
            profiles.append(p.masked())
    return {"profiles": profiles}


@router.get("/{profile_name}", dependencies=[Depends(require_admin)])
async def get_profile(profile_name: str):
    """Get a single profile (keys masked)."""
    profile = get(profile_name)
    if not profile:
        raise HTTPException(status_code=404, detail=f"Profile '{profile_name}' not found.")
    return profile.masked()


@router.delete("/{profile_name}", dependencies=[Depends(require_admin)])
async def delete_profile(profile_name: str):
    """Delete a profile."""
    if profile_name == "default":
        raise HTTPException(status_code=400, detail="Cannot delete the 'default' profile.")
    existed = delete(profile_name)
    if not existed:
        raise HTTPException(status_code=404, detail=f"Profile '{profile_name}' not found.")
    return {"deleted": profile_name}


@router.post("/test", dependencies=[Depends(require_admin)])
async def test_model(body: TestModelRequest):
    """
    Test a model + API key combination before saving it to a profile.
    Sends a minimal prompt and returns success/failure + latency.
    """
    import time

    litellm_model = f"{body.provider}/{body.model}"
    kwargs: dict = {
        "model": litellm_model,
        "messages": [{"role": "user", "content": body.prompt}],
        "max_tokens": 10,
        "temperature": 0.0,
    }
    if body.api_key:
        kwargs["api_key"] = body.api_key
    if body.api_base:
        kwargs["api_base"] = docker_safe_api_base(body.api_base)

    start = time.monotonic()
    try:
        if body.is_embedding:
            # Embedding models only support aembedding(), not acompletion()
            embed_kwargs = {k: v for k, v in kwargs.items() if k not in ("messages", "max_tokens", "temperature")}
            embed_kwargs["input"] = ["test"]
            resp = await litellm.aembedding(**embed_kwargs)
            latency_ms = int((time.monotonic() - start) * 1000)
            dims = len(resp.data[0]["embedding"]) if resp.data else 0
            log.info("Model test OK (embedding): %s — %dms, dims=%d", litellm_model, latency_ms, dims)
            return {
                "ok": True,
                "model": litellm_model,
                "reply": f"Embedding OK · {dims} dimensions",
                "latency_ms": latency_ms,
            }
        else:
            resp = await litellm.acompletion(**kwargs)
            latency_ms = int((time.monotonic() - start) * 1000)
            reply = resp.choices[0].message.content or ""
            log.info("Model test OK: %s — %dms", litellm_model, latency_ms)
            return {
                "ok": True,
                "model": litellm_model,
                "reply": reply.strip(),
                "latency_ms": latency_ms,
            }
    except Exception as exc:
        log.error("Model test FAILED: %s — %s: %s", litellm_model, type(exc).__name__, exc)
        return {
            "ok": False,
            "model": litellm_model,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
