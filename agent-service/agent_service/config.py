from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Admin security ─────────────────────────────────────────────────────────
    # Protects POST/DELETE /config/llm endpoints.
    # Generate: python -c "import secrets; print(secrets.token_hex(32))"
    admin_api_key: str = ""

    # ── Webhook security ───────────────────────────────────────────────────────
    # Shared with your app to verify HMAC-signed callbacks.
    webhook_hmac_secret: str = "change-me"

    # ── GitHub ─────────────────────────────────────────────────────────────────
    # Fine-grained PAT: contents read/write + pull-requests write
    github_token: str = ""

    # ── Infrastructure ─────────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    workspace_base_dir: str = "/workspaces"
    repo_cache_dir: str = "/repo-cache"

    # ── IDE Sandbox & Production Hardening ─────────────────────────────────────
    ide_engine: str = "adk"                         # "adk" | "langgraph"
    sandbox_mode: str = "local"                     # "local" | "docker"
    sandbox_image: str = "hyperagent-sandbox:latest"
    sandbox_runtime: str = ""                       # e.g. "runsc" for gVisor on Linux
    sandbox_memory: str = "1g"
    sandbox_cpus: str = "1.0"
    sandbox_pids_limit: int = 128
    allow_local_browse: bool = True

    # ── Run budget defaults ────────────────────────────────────────────────────
    # These are overridden per-profile via POST /config/llm
    run_max_tokens: int = 1_500_000
    run_max_usd: float = 5.0
    run_max_wallclock_seconds: int = 86400
    run_max_retries: int = 3

    # ── Observability (optional) ───────────────────────────────────────────────
    langfuse_public_key: Optional[str] = None
    langfuse_secret_key: Optional[str] = None
    langfuse_host: str = "https://cloud.langfuse.com"


settings = Settings()
