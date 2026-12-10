"""
ADK BaseLlm adapter wrapping Hyper Agent's LLMRouter.

Preserves all existing LLMRouter capabilities inside Google ADK:
  - Multi-provider profiles (~/.hyperagent/profiles.json + Redis)
  - Per-role model bindings (ARCHITECT, CODER, SELF_CORRECT) + fallback chains
  - Ollama OpenAI-compatible /v1 routing and docker_safe_api_base()
  - Text-based JSON tool call recovery (_extract_text_tool_calls)
  - Live token streaming and strict RunBudget accounting
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Callable, Optional

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from ...llm import BudgetExceededError, RunBudget
from ..ide import graph as _ide_graph
from ..ide.graph import _extract_text_tool_calls

log = logging.getLogger(__name__)


@dataclass
class AdkTurnRuntime:
    """Shared mutable per-turn runtime state across all ADK sub-agents."""

    session_id: str
    budget: RunBudget
    llm_calls: list[dict] = field(default_factory=list)
    on_event: Optional[Callable[[dict], None]] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    last_modified_by_call: dict[str, list[str]] = field(default_factory=dict)
    pending_tool_calls: list[dict] = field(default_factory=list)
    read_cache: dict[tuple[str, str, int, int], dict[str, Any]] = field(default_factory=dict)
    search_cache: dict[tuple, dict[str, Any]] = field(default_factory=dict)
    search_count: int = 0
    error_status: Optional[str] = None
    error_message: Optional[str] = None

    def emit(self, event: dict) -> None:
        if self.on_event:
            try:
                self.on_event(event)
            except Exception:
                pass


_RUNTIMES: dict[str, AdkTurnRuntime] = {}
_CANCEL_FLAGS: dict[str, threading.Event] = {}


def request_adk_cancel(session_id: str) -> None:
    """Signal an active ADK turn to stop at the next boundary."""
    ev = _CANCEL_FLAGS.setdefault(session_id, threading.Event())
    ev.set()
    rt = _RUNTIMES.get(session_id)
    if rt:
        rt.cancel_event.set()


def register_runtime(runtime: AdkTurnRuntime) -> None:
    ev = _CANCEL_FLAGS.setdefault(runtime.session_id, threading.Event())
    ev.clear()
    runtime.cancel_event = ev
    _RUNTIMES[runtime.session_id] = runtime


_DISCOVERY_CACHE_SPECS: dict[str, tuple[tuple[str, Any], ...]] = {
    "search_code": (("pattern", ""), ("sub_path", ""), ("glob", ""), ("fixed_strings", False)),
    "search_symbol": (("symbol", ""), ("language", "")),
    "find_files": (("pattern", ""), ("sub_path", "")),
    "list_files": (("sub_path", ""), ("max_depth", 4)),
    "get_file_symbols": (("file_path", ""),),
}


def discovery_cache_key(tool_name: str, args: dict[str, Any]) -> tuple | None:
    """Build a canonical cache key for read-only discovery tools, or None if uncacheable."""
    spec = _DISCOVERY_CACHE_SPECS.get(tool_name)
    if spec is None:
        return None
    values = []
    for key, default in spec:
        val = args.get(key, default)
        if val is None:
            val = default
        if isinstance(default, bool):
            val = bool(val)
        elif isinstance(default, int):
            val = int(val)
        else:
            val = str(val)
        values.append(val)
    return (tool_name, *values)


def get_runtime(session_id: str) -> Optional[AdkTurnRuntime]:
    return _RUNTIMES.get(session_id)


def clear_runtime(session_id: str) -> None:
    _RUNTIMES.pop(session_id, None)
    _CANCEL_FLAGS.pop(session_id, None)


def _safe_parse_tool_args(name: str, raw_args: Any) -> dict[str, Any]:
    """Parse tool arguments strictly; surface JSON syntax issues back to the model."""
    if isinstance(raw_args, dict):
        return raw_args
    if raw_args is None or (isinstance(raw_args, str) and not raw_args.strip()):
        return {}
    try:
        parsed = json.loads(raw_args)
    except Exception as exc:
        return {"__parse_error__": f"Invalid JSON arguments for '{name}': {exc}"}
    if not isinstance(parsed, dict):
        return {"__parse_error__": f"Tool '{name}' arguments must be a JSON object."}
    return parsed


def _schema_to_openai_params(decl_dict: dict[str, Any]) -> dict[str, Any]:
    """Convert a FunctionDeclaration dict to OpenAI function parameters JSON schema."""
    if "parameters_json_schema" in decl_dict and isinstance(decl_dict["parameters_json_schema"], dict):
        params = dict(decl_dict["parameters_json_schema"])
        params.setdefault("type", "object")
        params.setdefault("properties", {})
        return params

    raw_params = decl_dict.get("parameters")
    if not isinstance(raw_params, dict):
        return {"type": "object", "properties": {}}

    def _normalize(node: Any) -> Any:
        if isinstance(node, dict):
            out = {}
            for k, v in node.items():
                if k == "type" and isinstance(v, str):
                    out[k] = v.lower()
                else:
                    out[k] = _normalize(v)
            return out
        if isinstance(node, list):
            return [_normalize(x) for x in node]
        return node

    norm = _normalize(raw_params)
    norm.setdefault("type", "object")
    norm.setdefault("properties", {})
    return norm


def _llm_request_to_openai(llm_request: LlmRequest) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert an ADK LlmRequest directly into OpenAI/LiteLLM messages and tool schemas."""
    messages: list[dict[str, Any]] = []

    sys_inst = getattr(getattr(llm_request, "config", None), "system_instruction", None)
    if sys_inst:
        if isinstance(sys_inst, str):
            sys_text = sys_inst
        elif isinstance(sys_inst, types.Content) and sys_inst.parts:
            sys_text = "\n".join(p.text for p in sys_inst.parts if getattr(p, "text", None))
        elif isinstance(sys_inst, list):
            sys_text = "\n".join(str(x) for x in sys_inst)
        else:
            sys_text = str(sys_inst)
        if sys_text.strip():
            messages.append({"role": "system", "content": sys_text})

    for content in llm_request.contents or []:
        parts = content.parts or []
        role = content.role or "user"

        if role == "model":
            text_chunks = [p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False)]
            tool_calls = []
            for p in parts:
                fc = getattr(p, "function_call", None)
                if fc:
                    tool_calls.append({
                        "id": fc.id or f"call_{uuid.uuid4().hex[:8]}",
                        "type": "function",
                        "function": {
                            "name": fc.name or "",
                            "arguments": json.dumps(fc.args or {}),
                        },
                    })
            msg: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(text_chunks),
            }
            if tool_calls:
                msg["tool_calls"] = tool_calls
            if msg["content"] or tool_calls:
                messages.append(msg)
        else:
            text_chunks = [p.text for p in parts if getattr(p, "text", None)]
            image_blocks: list[dict[str, Any]] = []
            for p in parts:
                inline = getattr(p, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    raw = inline.data
                    b64 = base64.b64encode(raw).decode("ascii") if isinstance(raw, (bytes, bytearray)) else str(raw)
                    mime = getattr(inline, "mime_type", None) or "image/png"
                    image_blocks.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64}"},
                    })
            if image_blocks:
                content_blocks: list[dict[str, Any]] = []
                if text_chunks:
                    content_blocks.append({"type": "text", "text": "\n".join(text_chunks)})
                content_blocks.extend(image_blocks)
                messages.append({"role": "user", "content": content_blocks})
            elif text_chunks:
                messages.append({"role": "user", "content": "\n".join(text_chunks)})
            for p in parts:
                fr = getattr(p, "function_response", None)
                if fr:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": fr.id or fr.name or "",
                        "content": json.dumps(fr.response if fr.response is not None else {}),
                    })

    tools: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    cfg_tools = getattr(getattr(llm_request, "config", None), "tools", None) or []
    for t in cfg_tools:
        for decl in getattr(t, "function_declarations", None) or []:
            decl_dict = decl.model_dump(exclude_none=True, mode="json")
            name = decl_dict.get("name", "")
            if not name or name in seen_names:
                continue
            seen_names.add(name)
            tools.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": decl_dict.get("description", ""),
                    "parameters": _schema_to_openai_params(decl_dict),
                },
            })

    return messages, tools


def _mask_old_tool_call(tc: dict[str, Any], max_chars: int) -> dict[str, Any]:
    """Compact oversized older assistant tool-call payloads while keeping file identity."""
    fn = tc.get("function")
    if not isinstance(fn, dict):
        return tc
    raw_args = str(fn.get("arguments", "") or "")
    if len(raw_args) <= max_chars:
        return tc
    name = str(fn.get("name", ""))
    stub: dict[str, Any] = {"omitted": True, "tool": name, "chars": len(raw_args)}
    try:
        parsed = json.loads(raw_args)
        if isinstance(parsed, dict) and parsed.get("file_path"):
            stub["file_path"] = parsed["file_path"]
    except Exception:
        pass
    return {**tc, "function": {**fn, "arguments": json.dumps(stub)}}


def _mask_old_observations(messages: list[dict[str, Any]], *, keep_recent: int = 4, max_chars: int = 500) -> list[dict[str, Any]]:
    """Compress bulky older tool outputs, oversized assistant write-call args, and stale user images/@file dumps."""
    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    stale_tools = set(tool_indices[:-keep_recent]) if len(tool_indices) > keep_recent else set()

    tc_assistant_indices = [
        i for i, m in enumerate(messages) if m.get("role") == "assistant" and m.get("tool_calls")
    ]
    stale_tc_assistants = (
        set(tc_assistant_indices[:-keep_recent]) if len(tc_assistant_indices) > keep_recent else set()
    )

    user_indices = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    stale_users = set(user_indices[:-1]) if len(user_indices) > 1 else set()

    masked: list[dict[str, Any]] = []
    for idx, m in enumerate(messages):
        if idx in stale_tools:
            raw = str(m.get("content", ""))
            if len(raw) <= max_chars:
                masked.append(m)
                continue
            summary = f"Earlier tool output ({len(raw)} chars) omitted to save context."
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    if "file" in parsed:
                        summary = f"Earlier read/edit of {parsed['file']} ({len(raw)} chars) omitted."
                    elif "files" in parsed and isinstance(parsed["files"], list):
                        names = ", ".join(str(x.get("file", "")) for x in parsed["files"][:4])
                        summary = f"Earlier batch read ({names}) omitted."
                    elif "hits" in parsed:
                        summary = f"Earlier search ({len(parsed['hits'])} hits) omitted."
                    elif "command" in parsed:
                        summary = f"Earlier command '{parsed['command']}' (exit {parsed.get('exit_code')}) omitted."
            except Exception:
                pass
            masked.append({**m, "content": json.dumps({"omitted": True, "summary": summary})})
        elif idx in stale_tc_assistants:
            new_calls = [_mask_old_tool_call(tc, max_chars) for tc in m.get("tool_calls", [])]
            masked.append({**m, "tool_calls": new_calls})
        elif idx in stale_users:
            content = m.get("content")
            if isinstance(content, list):
                text_parts = [
                    str(b.get("text", ""))
                    for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                ]
                had_images = any(
                    isinstance(b, dict) and b.get("type") == "image_url" for b in content
                )
                combined = "\n".join(t for t in text_parts if t)
                if len(combined) > 2500:
                    combined = combined[:2000] + "\n... [earlier context omitted]"
                if had_images:
                    combined = f"{combined}\n[Earlier attached image omitted]".strip()
                masked.append({**m, "content": combined or "[Earlier attached image omitted]"})
            elif isinstance(content, str) and len(content) > 2500:
                masked.append({**m, "content": content[:2000] + "\n... [earlier context omitted]"})
            else:
                masked.append(m)
        else:
            masked.append(m)
    return masked


class ADKRouterLlm(BaseLlm):
    """Google ADK BaseLlm backed by Hyper Agent's LLMRouter."""

    model: str = "hyperagent/router"
    role: str = "CODER"
    agent_label: str = "agent"
    profile_name: str = "default"
    session_id: str = ""

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        runtime = get_runtime(self.session_id)
        if runtime and runtime.cancel_event.is_set():
            runtime.error_status = "canceled"
            runtime.error_message = "Stopped by user."
            yield LlmResponse(
                error_code="CANCELED",
                error_message="Stopped by user.",
                turn_complete=True,
            )
            return

        messages, tool_schemas = _llm_request_to_openai(llm_request)
        messages = _mask_old_observations(messages)

        if runtime:
            runtime.emit({
                "type": "llm_start",
                "role": self.role,
                "agent": self.agent_label,
            })

        on_token = None
        if runtime and runtime.on_event is not None:
            on_token = lambda tok: runtime.emit({"type": "token", "content": tok})

        try:
            resp = await _ide_graph._router.complete_with_tools(
                role=self.role,  # type: ignore[arg-type]
                messages=messages,
                tools=tool_schemas,
                budget=runtime.budget if runtime else None,
                profile_name=self.profile_name,
                on_token=on_token,
            )
        except BudgetExceededError as exc:
            if runtime:
                runtime.emit({"type": "llm_end"})
                runtime.error_status = "budget_exceeded"
                runtime.error_message = str(exc)
            yield LlmResponse(
                error_code="BUDGET_EXCEEDED",
                error_message=str(exc),
                turn_complete=True,
            )
            return
        except Exception as exc:
            log.error("[adk:%s:%s] LLM call failed: %s", self.session_id, self.agent_label, exc)
            if runtime:
                runtime.emit({"type": "llm_end"})
                runtime.error_status = "failed"
                runtime.error_message = str(exc)
            yield LlmResponse(
                error_code="LLM_ERROR",
                error_message=str(exc),
                turn_complete=True,
            )
            return

        if runtime:
            runtime.emit({"type": "llm_end"})
            runtime.llm_calls.append(resp.trace(self.role).model_dump())

        tool_calls = list(resp.tool_calls or [])
        if not tool_calls and tool_schemas:
            allowed_names = {
                t["function"]["name"]
                for t in tool_schemas
                if isinstance(t, dict) and isinstance(t.get("function"), dict)
            }
            tool_calls = _extract_text_tool_calls(resp.content, allowed_names)

        parts: list[types.Part] = []
        if resp.content and not tool_calls:
            parts.append(types.Part(text=resp.content))
        elif resp.content and tool_calls:
            # Keep accompanying reasoning text only if it wasn't just raw JSON fallback text
            if not any(tc.get("id", "").startswith("text_call_") for tc in tool_calls):
                parts.append(types.Part(text=resp.content))

        for tc in tool_calls:
            fn = tc.get("function", {}) if isinstance(tc, dict) else {}
            name = fn.get("name", "")
            if not name:
                continue
            call_id = tc.get("id") or f"call_{uuid.uuid4().hex[:10]}"
            args = _safe_parse_tool_args(name, fn.get("arguments", "{}"))
            parts.append(
                types.Part(
                    function_call=types.FunctionCall(
                        id=call_id,
                        name=name,
                        args=args,
                    )
                )
            )

        if not parts:
            parts.append(types.Part(text=""))

        usage = types.GenerateContentResponseUsageMetadata(
            prompt_token_count=resp.prompt_tokens,
            candidates_token_count=resp.completion_tokens,
            total_token_count=resp.prompt_tokens + resp.completion_tokens,
        )

        yield LlmResponse(
            model_version=resp.model_used,
            content=types.Content(role="model", parts=parts),
            usage_metadata=usage,
            turn_complete=True,
            custom_metadata={"streamed_via_hook": on_token is not None},
        )
