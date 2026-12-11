"""
Redis-backed LLM profile store.

A profile bundles everything needed to run the agent with a specific LLM setup:
  - Per-role model binding (provider + model + api_key + optional api_base)
  - Budget limits (tokens, USD, time, retries)

Profiles are stored in Redis as JSON under key  llm:profile:<name>
An index set at  llm:profiles  tracks all profile names.

API keys are always masked in GET responses — never returned in full.
"""

import json
import time
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import redis as redis_lib
from pydantic import BaseModel

from ..config import settings

log = logging.getLogger(__name__)

_PROFILE_PREFIX = "llm:profile:"
_PROFILES_INDEX = "llm:profiles"
_CACHE_TTL = 60  # seconds — in-memory cache to avoid Redis round-trips per LLM call
_LOCAL_CONFIG_PATH = Path.home() / ".hyperagent" / "profiles.json"

# Simple in-memory cache: profile_name -> (profile, loaded_at)
_cache: dict[str, tuple["LLMProfile", float]] = {}


def _save_local(profile: "LLMProfile") -> None:
    try:
        _LOCAL_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        data: dict[str, dict] = {}
        if _LOCAL_CONFIG_PATH.exists():
            data = json.loads(_LOCAL_CONFIG_PATH.read_text(encoding="utf-8"))
        data[profile.profile] = profile.model_dump()
        _LOCAL_CONFIG_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception as exc:
        log.warning("Could not write local profile store: %s", exc)


def _get_local(name: str) -> Optional["LLMProfile"]:
    try:
        if not _LOCAL_CONFIG_PATH.exists():
            return None
        data = json.loads(_LOCAL_CONFIG_PATH.read_text(encoding="utf-8"))
        raw = data.get(name)
        return LLMProfile.model_validate(raw) if raw else None
    except Exception as exc:
        log.warning("Could not read local profile store: %s", exc)
        return None


# ── Schema ────────────────────────────────────────────────────────────────────

class RoleConfig(BaseModel):
    provider: str           # gemini | groq | ollama | openai | anthropic | mistral | …
    model: str              # provider-specific model name, set via the Settings UI
    api_key: str = ""       # provider API key (stored in Redis; never returned unmasked)
    api_base: str = ""      # custom base URL — required for Ollama / vLLM / LocalAI
    fallbacks: list["RoleConfig"] = []

    def litellm_model(self) -> str:
        """Return the provider/model string LiteLLM expects."""
        return f"{self.provider}/{self.model}"

    def masked(self) -> "RoleConfig":
        """Return a copy with the API key partially hidden."""
        key = self.api_key
        masked_key = (key[:4] + "…" + key[-4:]) if len(key) > 8 else ("****" if key else "")
        return self.model_copy(update={
            "api_key": masked_key,
            "fallbacks": [f.masked() for f in self.fallbacks],
        })


class BudgetConfig(BaseModel):
    max_tokens: int = 1_500_000
    max_usd: float = 5.0
    max_wallclock_seconds: int = 86400
    max_retries: int = 3


def _provider_key_bucket(provider: str, api_base: str = "") -> str:
    prov = (provider or "").strip().lower()
    if prov in ("ollama", "ollama_chat") and "ollama.com" in (api_base or "").lower():
        return "ollama_cloud"
    if prov == "ollama":
        return "ollama_chat"
    return prov


class LLMProfile(BaseModel):
    profile: str
    roles: dict[str, RoleConfig]   # ARCHITECT | CODER | SELF_CORRECT | EMBEDDER
    provider_keys: dict[str, str] = {}
    budget: BudgetConfig = BudgetConfig()
    created_at: str = ""
    updated_at: str = ""

    def masked(self) -> "LLMProfile":
        """Return a safe copy for API responses — keys partially hidden."""
        masked_keys = {
            k: ((v[:4] + "…" + v[-4:]) if len(v) > 8 else ("****" if v else ""))
            for k, v in self.provider_keys.items()
        }
        return self.model_copy(update={
            "roles": {k: v.masked() for k, v in self.roles.items()},
            "provider_keys": masked_keys,
        })

    def get_role(self, role: str) -> Optional[RoleConfig]:
        return self.roles.get(role)

    def saved_api_key(self, provider: str, api_base: str = "") -> str:
        """Return the saved API key for provider/api_base from provider_keys or existing roles."""
        bucket = _provider_key_bucket(provider, api_base)
        if bucket in self.provider_keys and self.provider_keys[bucket]:
            return self.provider_keys[bucket]
        for rc in self.roles.values():
            if rc.api_key and _provider_key_bucket(rc.provider, rc.api_base) == bucket:
                return rc.api_key
        return ""


# ── Redis connection ───────────────────────────────────────────────────────────

def _conn() -> redis_lib.Redis:
    return redis_lib.from_url(settings.redis_url, decode_responses=True)


# ── CRUD ──────────────────────────────────────────────────────────────────────

def save(profile: LLMProfile) -> LLMProfile:
    """Create or update a profile. Returns the saved profile."""
    now = datetime.now(timezone.utc).isoformat()
    merged_keys = dict(profile.provider_keys)
    for rc in profile.roles.values():
        if rc.api_key:
            merged_keys[_provider_key_bucket(rc.provider, rc.api_base)] = rc.api_key
    update_fields: dict = {"updated_at": now, "provider_keys": merged_keys}
    if not profile.created_at:
        update_fields["created_at"] = now
    profile = profile.model_copy(update=update_fields)

    try:
        r = _conn()
        r.set(f"{_PROFILE_PREFIX}{profile.profile}", profile.model_dump_json())
        r.sadd(_PROFILES_INDEX, profile.profile)
    except Exception as exc:
        log.warning("Redis unavailable while saving profile '%s', using local store: %s", profile.profile, exc)

    _save_local(profile)

    # Invalidate cache
    _cache.pop(profile.profile, None)

    log.info("Saved LLM profile '%s'", profile.profile)
    return profile


def get(name: str) -> Optional[LLMProfile]:
    """Load a profile by name. Checks cache → Redis → local ~/.hypercoder/profiles.json."""
    # Check in-memory cache first
    if name in _cache:
        cached_profile, loaded_at = _cache[name]
        if time.monotonic() - loaded_at < _CACHE_TTL:
            return cached_profile

    try:
        r = _conn()
        raw = r.get(f"{_PROFILE_PREFIX}{name}")
        if raw:
            profile = LLMProfile.model_validate_json(raw)
            _cache[name] = (profile, time.monotonic())
            return profile
    except Exception as exc:
        log.debug("Redis unavailable for get('%s'): %s", name, exc)

    local_profile = _get_local(name)
    if local_profile:
        _cache[name] = (local_profile, time.monotonic())
        # Re-hydrate Redis if it was restarted/flushed
        try:
            r = _conn()
            r.set(f"{_PROFILE_PREFIX}{name}", local_profile.model_dump_json())
            r.sadd(_PROFILES_INDEX, name)
        except Exception:
            pass
    return local_profile


def list_profiles() -> list[str]:
    """Return all saved profile names across Redis and local store."""
    names: set[str] = set()
    try:
        r = _conn()
        names.update(r.smembers(_PROFILES_INDEX))
    except Exception:
        pass
    try:
        if _LOCAL_CONFIG_PATH.exists():
            data = json.loads(_LOCAL_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                names.update(data.keys())
    except Exception:
        pass
    return sorted(names)


def delete(name: str) -> bool:
    """Delete a profile. Returns True if it existed."""
    deleted = 0
    try:
        r = _conn()
        deleted = r.delete(f"{_PROFILE_PREFIX}{name}")
        r.srem(_PROFILES_INDEX, name)
    except Exception:
        pass
    try:
        if _LOCAL_CONFIG_PATH.exists():
            data = json.loads(_LOCAL_CONFIG_PATH.read_text(encoding="utf-8"))
            if name in data:
                del data[name]
                _LOCAL_CONFIG_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
                deleted = max(deleted, 1)
    except Exception:
        pass
    _cache.pop(name, None)
    log.info("Deleted LLM profile '%s'", name)
    return deleted > 0


def get_or_fallback(name: str) -> Optional[LLMProfile]:
    """
    Load profile by name.
    Only falls back to 'default' when name is empty or 'default' so an explicit
    profile (e.g. 'ollama-project') never silently runs on a different provider.
    """
    target = (name or "default").strip() or "default"
    return get(target)


# ── Known-bad model names that need to be replaced on boot ────────────────────
_BAD_MODELS = {
    "gemini-2.0-flash",         # deprecated 2026 — use gemini-3.5-flash
    "gemini-2.0-flash-lite",    # deprecated 2026
    "openai/gpt-oss-20b",       # never valid on Groq
    "gpt-oss-20b",
    "llama-3.3-70b-versatile",  # decommissioned on Groq 2026
    "llama-3.1-70b-versatile",  # decommissioned on Groq 2026
    "llama-3.1-8b-instant",     # decommissioned on Groq 2026
}


def check_profile_health() -> None:
    """
    Startup health check: warn if the default profile is missing or uses known-bad model names.

    Read-only — never modifies the profile. Update the profile via the Settings UI.
    """
    existing = get("default")
    if existing is None:
        log.warning("No default LLM profile found. Create one via Settings → Agent LLM Profiles.")
        return
    for role_name, cfg in existing.roles.items():
        if cfg.model in _BAD_MODELS:
            log.warning("Profile 'default' role %s uses deprecated model '%s' — "
                        "update it via Settings → Agent LLM Profiles.", role_name, cfg.model)
        for fb in cfg.fallbacks:
            if fb.model in _BAD_MODELS:
                log.warning("Profile 'default' role %s fallback uses deprecated model '%s' — "
                            "update it via Settings → Agent LLM Profiles.", role_name, fb.model)
