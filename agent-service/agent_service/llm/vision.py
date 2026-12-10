"""
Vision Bridge for text-only coding models.

When the active CODER model does not support image inputs (e.g. qwen2.5-coder),
images are automatically routed through a configured `VISION` role or an
auto-detected local Ollama vision model (e.g. qwen2.5vl:3b, glm-ocr, gemma4)
to extract visible text, code, errors, and UI layout before calling CODER.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

import httpx
import litellm

from .profile_store import RoleConfig, get_or_fallback
from .router import docker_safe_api_base

log = logging.getLogger(__name__)

_VISION_MODEL_KEYWORDS = (
    "vl",
    "vision",
    "llava",
    "bakllava",
    "moondream",
    "minicpm-v",
    "ocr",
    "gemma4",
    "gemma3",
    "pixtral",
    "llama-3.2-11b",
    "llama-3.2-90b",
    "qwen3.5",
)

_CLOUD_VISION_PREFIXES = (
    "gemini",
    "claude-3",
    "claude-sonnet-4",
    "claude-opus-4",
    "claude-haiku-4",
    "gpt-4o",
    "gpt-4.1",
    "gpt-4-turbo",
    "gpt-5",
    "o1",
    "o3",
    "o4",
)


def is_vision_capable(provider: str, model: str) -> bool:
    """Heuristic check for whether provider/model natively accepts image inputs."""
    prov = (provider or "").strip().lower()
    mod = (model or "").strip().lower()
    if not mod:
        return False
    if prov in ("gemini", "google", "vertex_ai"):
        return True
    if prov == "anthropic" and any(k in mod for k in ("claude-3", "claude-4", "sonnet-4", "opus-4", "haiku-4")):
        return True
    if any(mod.startswith(p) or f"/{p}" in mod for p in _CLOUD_VISION_PREFIXES):
        return True
    return any(kw in mod for kw in _VISION_MODEL_KEYWORDS)


def _rank_vision_models(names: list[str]) -> list[str]:
    vision_models = [n for n in names if any(kw in n.lower() for kw in _VISION_MODEL_KEYWORDS)]
    # Prefer dedicated VL models (qwen2.5vl, llava, minicpm-v) over OCR/general ones
    priority = ("vl", "llava", "minicpm-v", "gemma4", "gemma3", "ocr")

    def _rank(name: str) -> tuple[int, str]:
        low = name.lower()
        for idx, kw in enumerate(priority):
            if kw in low:
                return (idx, low)
        return (len(priority), low)

    return sorted(vision_models, key=_rank)


def detect_local_ollama_vision_models(base_url: str = "http://localhost:11434") -> list[str]:
    """Return installed local Ollama models that appear to support vision, ordered by preference."""
    url = docker_safe_api_base(base_url).rstrip("/") + "/api/tags"
    try:
        resp = httpx.get(url, timeout=2.5)
        resp.raise_for_status()
        names = [m["name"] for m in resp.json().get("models", []) if m.get("name")]
    except Exception:
        return []
    return _rank_vision_models(names)


async def detect_local_ollama_vision_models_async(base_url: str = "http://localhost:11434") -> list[str]:
    """Async variant of detect_local_ollama_vision_models using httpx.AsyncClient."""
    url = docker_safe_api_base(base_url).rstrip("/") + "/api/tags"
    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            names = [m["name"] for m in resp.json().get("models", []) if m.get("name")]
    except Exception:
        return []
    return _rank_vision_models(names)


def _coder_ollama_base(profile_name: str) -> tuple[Optional[RoleConfig], str]:
    profile = get_or_fallback(profile_name)
    if profile:
        explicit = profile.get_role("VISION")
        if explicit and explicit.model:
            return explicit, ""
        coder = profile.get_role("CODER")
        base_url = (
            coder.api_base
            if coder and coder.provider in ("ollama", "ollama_chat") and coder.api_base
            else "http://localhost:11434"
        )
        return None, base_url
    return None, "http://localhost:11434"


def resolve_vision_role_config(profile_name: str = "default") -> Optional[RoleConfig]:
    """Resolve explicit VISION role, or auto-detect a local Ollama vision model."""
    explicit, base_url = _coder_ollama_base(profile_name)
    if explicit:
        return explicit
    local_models = detect_local_ollama_vision_models(base_url)
    if local_models:
        return RoleConfig(provider="ollama_chat", model=local_models[0], api_base=base_url)
    return None


async def resolve_vision_role_config_async(profile_name: str = "default") -> Optional[RoleConfig]:
    """Async variant of resolve_vision_role_config."""
    explicit, base_url = _coder_ollama_base(profile_name)
    if explicit:
        return explicit
    local_models = await detect_local_ollama_vision_models_async(base_url)
    if local_models:
        return RoleConfig(provider="ollama_chat", model=local_models[0], api_base=base_url)
    return None


def _build_vision_kwargs(vision_cfg: RoleConfig, images: list[dict], user_prompt: str) -> dict:
    prompt_text = (
        "Describe the attached image(s) in complete detail for a software developer. "
        "Transcribe any visible error messages, stack traces, terminal output, code snippets, "
        "file paths, and UI elements verbatim."
    )
    if user_prompt.strip():
        prompt_text += f"\n\nUser's question about the image(s): {user_prompt.strip()}"

    content_blocks: list[dict] = [{"type": "text", "text": prompt_text}]
    for img in images:
        if img.get("data_b64"):
            content_blocks.append({
                "type": "image_url",
                "image_url": {"url": f"data:{img.get('mime_type', 'image/png')};base64,{img['data_b64']}"},
            })

    kwargs: dict = {
        "model": vision_cfg.litellm_model(),
        "messages": [{"role": "user", "content": content_blocks}],
        "temperature": 0.1,
        "timeout": 90,
    }
    if vision_cfg.api_key:
        kwargs["api_key"] = vision_cfg.api_key
    if vision_cfg.api_base:
        kwargs["api_base"] = docker_safe_api_base(vision_cfg.api_base)

    if vision_cfg.provider in ("ollama", "ollama_chat"):
        base = docker_safe_api_base(vision_cfg.api_base or "http://localhost:11434").rstrip("/")
        if not base.endswith("/v1"):
            base = f"{base}/v1"
        kwargs["model"] = f"openai/{vision_cfg.model}"
        kwargs["api_base"] = base
        kwargs["api_key"] = vision_cfg.api_key or "ollama"
    return kwargs


def _coder_supports_vision(profile_name: str) -> bool:
    profile = get_or_fallback(profile_name)
    coder = profile.get_role("CODER") if profile else None
    return bool(coder and is_vision_capable(coder.provider, coder.model))


def _format_vision_result(vision_cfg: RoleConfig, raw_content: Optional[str]) -> str:
    desc = (raw_content or "").strip()
    if not desc:
        return f"[Vision model {vision_cfg.model} returned an empty description.]"
    return f"[Attached Image Description (analyzed by {vision_cfg.model})]:\n{desc}"


_MISSING_VISION_NOTE = (
    "[Note: An image was attached, but the active coding model does not support images "
    "and no local Ollama vision model was detected. Run /vision to configure one.]"
)


def describe_images_if_needed(
    images: list[dict],
    profile_name: str = "default",
    user_prompt: str = "",
    *,
    on_event: Optional[Callable[[dict], None]] = None,
) -> tuple[str, list[dict]]:
    """If CODER does not support vision, describe images via VISION model and strip raw image bytes."""
    if not images:
        return "", []
    if _coder_supports_vision(profile_name):
        return "", images

    vision_cfg = resolve_vision_role_config(profile_name)
    if not vision_cfg:
        return _MISSING_VISION_NOTE, []

    if on_event:
        on_event({"type": "tool_start", "name": "vision", "args": {"model": vision_cfg.model}})
    try:
        resp = litellm.completion(**_build_vision_kwargs(vision_cfg, images, user_prompt))
        if on_event:
            on_event({"type": "tool_end", "name": "vision", "args": {"model": vision_cfg.model}, "modified": []})
        return _format_vision_result(vision_cfg, resp.choices[0].message.content), []
    except Exception as exc:
        log.warning("Vision bridge (%s) failed: %s", vision_cfg.model, exc)
        if on_event:
            on_event({"type": "tool_end", "name": "vision", "args": {"model": vision_cfg.model}, "modified": []})
        return f"[Failed to analyze attached image via {vision_cfg.model}: {exc}]", []


async def describe_images_if_needed_async(
    images: list[dict],
    profile_name: str = "default",
    user_prompt: str = "",
    *,
    on_event: Optional[Callable[[dict], None]] = None,
) -> tuple[str, list[dict]]:
    """Non-blocking async image description bridge for the ADK orchestrator loop."""
    if not images:
        return "", []
    if _coder_supports_vision(profile_name):
        return "", images

    vision_cfg = await resolve_vision_role_config_async(profile_name)
    if not vision_cfg:
        return _MISSING_VISION_NOTE, []

    if on_event:
        on_event({"type": "tool_start", "name": "vision", "args": {"model": vision_cfg.model}})
    try:
        resp = await litellm.acompletion(**_build_vision_kwargs(vision_cfg, images, user_prompt))
        if on_event:
            on_event({"type": "tool_end", "name": "vision", "args": {"model": vision_cfg.model}, "modified": []})
        return _format_vision_result(vision_cfg, resp.choices[0].message.content), []
    except Exception as exc:
        log.warning("Vision bridge (%s) failed: %s", vision_cfg.model, exc)
        if on_event:
            on_event({"type": "tool_end", "name": "vision", "args": {"model": vision_cfg.model}, "modified": []})
        return f"[Failed to analyze attached image via {vision_cfg.model}: {exc}]", []
