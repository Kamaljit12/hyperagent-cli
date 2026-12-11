"""
Single call site for every LLM request in the agent service.

Usage:
    router = LLMRouter()
    response = await router.complete(
        role="ARCHITECT",
        messages=[{"role": "user", "content": "..."}],
        response_schema=TechnicalSpec,
        budget=run_budget,
        profile_name="my-setup",   # loaded from Redis profile store
    )
    spec = response.parsed
"""

import asyncio
import os
import time
import logging
from pathlib import Path
from typing import Literal, Optional, Type

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("LITELLM_LOG", "ERROR")

import litellm
from pydantic import BaseModel

from ..config import settings
from .budget import RunBudget, BudgetExceededError
from .structured import (
    supports_json_mode,
    build_schema_prompt,
    parse_response,
    reformat_prompt,
)
from .profile_store import LLMProfile, RoleConfig, get_or_fallback

log = logging.getLogger(__name__)

Role = Literal["ARCHITECT", "CODER", "SELF_CORRECT", "EMBEDDER", "VISION"]


def _running_in_docker() -> bool:
    return Path("/.dockerenv").exists() or os.environ.get("RUNNING_IN_DOCKER") == "1"


def docker_safe_api_base(api_base: str) -> str:
    """Rewrite localhost/127.0.0.1 → host.docker.internal only when inside Docker."""
    if not api_base or not _running_in_docker():
        return api_base
    return (
        api_base
        .replace("localhost", "host.docker.internal")
        .replace("127.0.0.1", "host.docker.internal")
    )


class LLMCallTrace(BaseModel):
    role: str
    model_used: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: int
    fell_back: bool = False


class LLMResponse(BaseModel):
    content: str
    parsed: Optional[object] = None
    tool_calls: list[dict] = []
    model_used: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: int
    fell_back: bool = False

    def trace(self, role: str) -> LLMCallTrace:
        return LLMCallTrace(
            role=role,
            model_used=self.model_used,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            cost_usd=self.cost_usd,
            latency_ms=self.latency_ms,
            fell_back=self.fell_back,
        )


_TRANSIENT_MARKERS = (
    "503",
    "429",
    "unavailable",
    "high demand",
    "resource_exhausted",
    "rate limit",
    "overloaded",
    "temporarily",
    "try again later",
    "timeout",
    "timed out",
    "connection",
    "reset by peer",
    "broken pipe",
    "eof",
)


_COOLDOWN_SECONDS = 60.0
_PROVIDER_COOLDOWNS: dict[tuple[str, str, str], float] = {}


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_MARKERS)


def _cooldown_key(role_cfg: RoleConfig) -> tuple[str, str, str]:
    key_tail = (role_cfg.api_key or "")[-6:]
    return (role_cfg.litellm_model(), role_cfg.api_base or "", key_tail)


def _in_cooldown(role_cfg: RoleConfig) -> bool:
    until = _PROVIDER_COOLDOWNS.get(_cooldown_key(role_cfg), 0.0)
    return time.monotonic() < until


def _mark_cooldown(role_cfg: RoleConfig) -> None:
    _PROVIDER_COOLDOWNS[_cooldown_key(role_cfg)] = time.monotonic() + _COOLDOWN_SECONDS


def _compute_token_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Compute USD cost from prompt/completion token counts via LiteLLM pricing tables."""
    if not model or (prompt_tokens <= 0 and completion_tokens <= 0):
        return 0.0
    try:
        prompt_cost, completion_cost = litellm.cost_per_token(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        return float((prompt_cost or 0.0) + (completion_cost or 0.0))
    except Exception:
        return 0.0


def _retry_delay_or_cooldown(
    role_cfg: RoleConfig,
    exc: Exception,
    attempt: int,
    max_attempts: int,
    *,
    streamed_any: bool,
    chain_len: int,
) -> float | None:
    """Return backoff delay in seconds if retryable, else mark provider cooldown when transient."""
    transient = _is_transient_error(exc)
    if not streamed_any and attempt + 1 < max_attempts and transient:
        return 1.0 * (attempt + 1)
    if transient and chain_len > 1:
        _mark_cooldown(role_cfg)
    return None


class LLMRouter:
    def __init__(self):
        litellm.set_verbose = False
        litellm.suppress_debug_info = True
        litellm.drop_params = True

    # ── Profile-based model chain ──────────────────────────────────────────────

    def _chain_from_profile(self, role: Role, profile: LLMProfile) -> list[RoleConfig]:
        """Return [primary_role_config, ...fallback_role_configs] from a profile."""
        role_cfg = profile.get_role(role)
        if not role_cfg:
            raise RuntimeError(
                f"Profile '{profile.profile}' has no config for role '{role}'. "
                f"Available roles: {list(profile.roles.keys())}"
            )
        return [role_cfg] + role_cfg.fallbacks

    def _healthy_chain(self, role: Role, profile: LLMProfile) -> list[RoleConfig]:
        chain = self._chain_from_profile(role, profile)
        if len(chain) > 1:
            healthy = [cfg for cfg in chain if not _in_cooldown(cfg)]
            if healthy:
                return healthy
        return chain

    # ── Per-RoleConfig kwargs for LiteLLM ─────────────────────────────────────

    def _build_kwargs(self, role_cfg: RoleConfig, messages: list[dict], response_schema, temperature: float) -> dict:
        kwargs: dict = {
            "model": role_cfg.litellm_model(),
            "messages": messages,
            "temperature": temperature,
            "timeout": 90,  # hard timeout — prevents silent hangs on slow/rate-limited providers
        }

        # Inject API key if set in the profile
        if role_cfg.api_key:
            kwargs["api_key"] = role_cfg.api_key

        # Inject custom base URL (Ollama / vLLM / LocalAI) — rewrite localhost for Docker
        if role_cfg.api_base:
            kwargs["api_base"] = docker_safe_api_base(role_cfg.api_base)

        # JSON mode for providers that support it
        if response_schema and supports_json_mode(role_cfg.litellm_model()):
            kwargs["response_format"] = {"type": "json_object"}

        return kwargs

    # ── Main call ──────────────────────────────────────────────────────────────

    async def complete(
        self,
        role: Role,
        messages: list[dict],
        response_schema: Optional[Type[BaseModel]] = None,
        temperature: float = 0.2,
        budget: Optional[RunBudget] = None,
        profile_name: str = "default",
    ) -> LLMResponse:
        # Load profile from Redis (cached, ~1ms)
        profile = get_or_fallback(profile_name)
        if not profile:
            raise RuntimeError(
                f"No LLM profile found (tried '{profile_name}' and 'default'). "
                "Create one via POST /config/llm before running agents."
            )

        chain = self._healthy_chain(role, profile)
        last_error: Exception | None = None
        max_attempts = 3

        for idx, role_cfg in enumerate(chain):
            fell_back = idx > 0
            msgs = list(messages)

            # For providers without native JSON mode, inject schema into system prompt
            if response_schema and not supports_json_mode(role_cfg.litellm_model()):
                schema_hint = build_schema_prompt(response_schema)
                if msgs and msgs[0]["role"] == "system":
                    msgs[0] = {**msgs[0], "content": msgs[0]["content"] + schema_hint}
                else:
                    msgs.insert(0, {"role": "system", "content": schema_hint})

            kwargs = self._build_kwargs(role_cfg, msgs, response_schema, temperature)

            for attempt in range(max_attempts):
                if budget:
                    budget.check_not_exceeded()

                try:
                    start = time.monotonic()
                    raw_response = await litellm.acompletion(**kwargs)
                    latency_ms = int((time.monotonic() - start) * 1000)

                    content: str = raw_response.choices[0].message.content or ""
                    usage = raw_response.usage
                    prompt_tokens = usage.prompt_tokens if usage else 0
                    completion_tokens = usage.completion_tokens if usage else 0

                    try:
                        cost = litellm.completion_cost(completion_response=raw_response)
                    except Exception:
                        cost = _compute_token_cost(role_cfg.litellm_model(), prompt_tokens, completion_tokens)

                    parsed = None
                    if response_schema:
                        try:
                            parsed = parse_response(content, response_schema)
                        except ValueError as parse_err:
                            # One reformat retry on parse failure
                            log.warning("Parse failed for %s, attempting reformat: %s",
                                        role_cfg.litellm_model(), parse_err)
                            fix_kwargs = self._build_kwargs(role_cfg, msgs + reformat_prompt(content, response_schema, str(parse_err)), None, 0.1)
                            fix_resp = await litellm.acompletion(**fix_kwargs)
                            fix_content = fix_resp.choices[0].message.content or ""
                            parsed = parse_response(fix_content, response_schema)
                            content = fix_content
                            fix_usage = getattr(fix_resp, "usage", None)
                            if fix_usage:
                                prompt_tokens += fix_usage.prompt_tokens or 0
                                completion_tokens += fix_usage.completion_tokens or 0
                            try:
                                cost += litellm.completion_cost(completion_response=fix_resp)
                            except Exception:
                                pass

                    result = LLMResponse(
                        content=content,
                        parsed=parsed,
                        model_used=role_cfg.litellm_model(),
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        cost_usd=cost,
                        latency_ms=latency_ms,
                        fell_back=fell_back,
                    )

                    if budget:
                        budget.record_call(
                            tokens=result.prompt_tokens + result.completion_tokens,
                            cost_usd=result.cost_usd,
                        )

                    if fell_back:
                        log.info("Role %s fell back to %s", role, role_cfg.litellm_model())

                    return result

                except BudgetExceededError:
                    raise
                except Exception as exc:
                    delay = _retry_delay_or_cooldown(
                        role_cfg, exc, attempt, max_attempts,
                        streamed_any=False, chain_len=len(chain),
                    )
                    if delay is not None:
                        log.info(
                            "Transient error on %s (attempt %d/%d), retrying in %.1fs: %s",
                            role_cfg.litellm_model(), attempt + 1, max_attempts, delay, exc,
                        )
                        await asyncio.sleep(delay)
                        continue
                    log.warning("Model %s failed for role %s: %s",
                                role_cfg.litellm_model(), role, exc)
                    last_error = exc
                    break

        raise RuntimeError(
            f"All providers exhausted for role '{role}' "
            f"(profile='{profile_name}'). Last error: {last_error}"
        )

    async def complete_with_tools(
        self,
        role: Role,
        messages: list[dict],
        tools: list[dict],
        temperature: float = 0.2,
        budget: Optional[RunBudget] = None,
        profile_name: str = "default",
        on_token: Optional[object] = None,
    ) -> LLMResponse:
        """Execute a tool-calling completion with fallback chain, optional streaming, and budget metering."""
        profile = get_or_fallback(profile_name)
        if not profile:
            raise RuntimeError(
                f"No LLM profile found (tried '{profile_name}' and 'default'). "
                "Create one via POST /config/llm before running agents."
            )

        chain = self._healthy_chain(role, profile)
        last_error: Exception | None = None

        for idx, role_cfg in enumerate(chain):
            if budget:
                budget.check_not_exceeded()

            fell_back = idx > 0
            kwargs = self._build_kwargs(role_cfg, list(messages), None, temperature)
            # Route Ollama through its OpenAI-compatible /v1 endpoint so LiteLLM
            # passes `tools` and `tool_calls` natively without dropping them.
            if role_cfg.provider in ("ollama", "ollama_chat"):
                base = docker_safe_api_base(role_cfg.api_base or "http://localhost:11434").rstrip("/")
                if not base.endswith("/v1"):
                    base = f"{base}/v1"
                kwargs["model"] = f"openai/{role_cfg.model}"
                kwargs["api_base"] = base
                kwargs["api_key"] = role_cfg.api_key or "ollama"
                kwargs["drop_params"] = False
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            if on_token is not None:
                kwargs["stream"] = True
                kwargs["stream_options"] = {"include_usage": True}

            max_attempts = 3
            for attempt in range(max_attempts):
                streamed_any = False
                try:
                    start = time.monotonic()
                    if on_token is not None:
                        stream = await litellm.acompletion(**kwargs)
                        content_parts: list[str] = []
                        tc_accum: dict[int, dict] = {}
                        prompt_tokens = 0
                        completion_tokens = 0
                        async for chunk in stream:
                            usage_chunk = getattr(chunk, "usage", None)
                            if usage_chunk:
                                prompt_tokens = getattr(usage_chunk, "prompt_tokens", 0) or prompt_tokens
                                completion_tokens = getattr(usage_chunk, "completion_tokens", 0) or completion_tokens
                            choices = getattr(chunk, "choices", None) or []
                            if not choices:
                                continue
                            delta = getattr(choices[0], "delta", None)
                            if not delta:
                                continue
                            text_delta = getattr(delta, "content", None)
                            if text_delta:
                                streamed_any = True
                                content_parts.append(text_delta)
                                on_token(text_delta)
                            raw_tc_deltas = getattr(delta, "tool_calls", None) or []
                            for tc_d in raw_tc_deltas:
                                t_idx = getattr(tc_d, "index", 0) or 0
                                entry = tc_accum.setdefault(
                                    t_idx,
                                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                                )
                                if getattr(tc_d, "id", None):
                                    entry["id"] = tc_d.id
                                fn_d = getattr(tc_d, "function", None)
                                if fn_d:
                                    if getattr(fn_d, "name", None):
                                        entry["function"]["name"] += fn_d.name
                                    if getattr(fn_d, "arguments", None):
                                        entry["function"]["arguments"] += fn_d.arguments
                        latency_ms = int((time.monotonic() - start) * 1000)
                        content = "".join(content_parts)
                        tool_calls = [tc_accum[k] for k in sorted(tc_accum)]
                        cost = _compute_token_cost(
                            role_cfg.litellm_model(), prompt_tokens, completion_tokens
                        )
                    else:
                        raw_response = await litellm.acompletion(**kwargs)
                        latency_ms = int((time.monotonic() - start) * 1000)

                        msg = raw_response.choices[0].message
                        content = msg.content or ""
                        raw_calls = getattr(msg, "tool_calls", None) or []
                        tool_calls = []
                        for tc in raw_calls:
                            if isinstance(tc, dict):
                                tool_calls.append(tc)
                            else:
                                fn = getattr(tc, "function", None)
                                tool_calls.append({
                                    "id": getattr(tc, "id", ""),
                                    "type": "function",
                                    "function": {
                                        "name": getattr(fn, "name", "") if fn else "",
                                        "arguments": getattr(fn, "arguments", "{}") if fn else "{}",
                                    },
                                })

                        usage = getattr(raw_response, "usage", None)
                        prompt_tokens = usage.prompt_tokens if usage else 0
                        completion_tokens = usage.completion_tokens if usage else 0
                        try:
                            cost = litellm.completion_cost(completion_response=raw_response)
                        except Exception:
                            cost = 0.0

                    result = LLMResponse(
                        content=content,
                        tool_calls=tool_calls,
                        model_used=role_cfg.litellm_model(),
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        cost_usd=cost,
                        latency_ms=latency_ms,
                        fell_back=fell_back,
                    )

                    if budget:
                        budget.record_call(
                            tokens=result.prompt_tokens + result.completion_tokens,
                            cost_usd=result.cost_usd,
                        )

                    return result
                except BudgetExceededError:
                    raise
                except Exception as exc:
                    delay = _retry_delay_or_cooldown(
                        role_cfg, exc, attempt, max_attempts,
                        streamed_any=streamed_any, chain_len=len(chain),
                    )
                    if delay is not None:
                        log.info(
                            "Transient error on %s (attempt %d/%d), retrying in %.1fs: %s",
                            role_cfg.litellm_model(), attempt + 1, max_attempts, delay, exc,
                        )
                        await asyncio.sleep(delay)
                        continue
                    log.warning("Model %s failed for role %s (tools): %s",
                                role_cfg.litellm_model(), role, exc)
                    last_error = exc
                    break

        raise RuntimeError(
            f"All providers exhausted for role '{role}' "
            f"(profile='{profile_name}'). Last error: {last_error}"
        )
