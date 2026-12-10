"""
Architect agent LangGraph nodes.

Graph: prepare_repo → investigate_code → synthesize_spec → dispatch_spec
"""

import asyncio
import logging
import os
from pathlib import Path

from ...checkpointer import delete_checkpoint
from ...config import settings
from ...llm import LLMRouter, RunBudget, BudgetExceededError
from ...schemas.state import TechnicalSpec, FileModificationPlan, get_budget
from ...schemas.webhooks import WebhookPayload, BudgetReport, LLMCallSummary
from ...tools import search, file_summary, extract_symbols, read_lines
from ...webhook import send_webhook
from ...workspace import WorkspaceManager

log = logging.getLogger(__name__)

_router = LLMRouter()
_workspace = WorkspaceManager()


# ── Node 1: Clone / checkout repo ─────────────────────────────────────────────

def node_prepare_repo(state: dict) -> dict:
    task_id = state["task_id"]
    repo_url = state["repo_url"]
    base_branch = state["base_branch"]

    try:
        repo_path = _workspace.setup(task_id, repo_url, base_branch)
        # Build a directory tree snapshot (top 3 levels, exclude .git)
        tree_lines = []
        root = Path(repo_path)
        for p in sorted(root.rglob("*")):
            if ".git" in p.parts:
                continue
            depth = len(p.relative_to(root).parts)
            if depth > 3:
                continue
            indent = "  " * (depth - 1)
            tree_lines.append(f"{indent}{p.name}{'/' if p.is_dir() else ''}")

        repo_tree = "\n".join(tree_lines[:200])  # cap at 200 lines
        log.info("[%s] Repo prepared at %s", task_id, repo_path)

        return {**state, "workspace_path": str(repo_path), "repo_tree": repo_tree, "status": "analyzing"}
    except Exception as exc:
        log.error("[%s] prepare_repo failed: %s", task_id, exc)
        return {**state, "status": "failed", "error_message": str(exc)}


# ── Node 2: Iterative code investigation (Hyper Agent in read-only `ask` mode) ──

def node_investigate_code(state: dict) -> dict:
    if state.get("status") == "failed":
        return state  # routed away by graph, but safety net

    task_id = state["task_id"]
    repo_path = state["workspace_path"]
    description = state["description"]
    repo_tree = state.get("repo_tree", "")
    profile_name = state.get("llm_profile", "default")
    budget = get_budget(state)
    llm_calls: list = state.get("llm_calls", [])

    from ..ide import delete_ide_session, run_ide_turn

    inv_session_id = f"analyze-inv-{task_id}"
    investigation_prompt = (
        "You are running in strict READ-ONLY analyzer mode to diagnose an issue and prepare "
        "findings for a TechnicalSpec.\n\n"
        f"Issue / Bug Description:\n{description}\n\n"
        f"Repository Tree (top 3 levels):\n{repo_tree}\n\n"
        "Instructions:\n"
        "1. Use your read-only tools (list_files, search_code, read_file_lines, get_file_symbols, git_log) "
        "to thoroughly investigate the codebase and trace the root cause.\n"
        "2. Inspect the actual implementation files, callers, schemas, and related tests.\n"
        "3. Provide a precise, evidence-backed engineering diagnosis covering:\n"
        "   - Root cause (exact file paths, symbols, and line numbers)\n"
        "   - Affected files and exact changes needed in each\n"
        "   - Step-by-step fix plan and verification commands\n"
        "   - Risks or edge cases to watch out for"
    )

    try:
        res = run_ide_turn(
            session_id=inv_session_id,
            workspace_path=repo_path,
            prompt=investigation_prompt,
            mode="ask",  # Strict read-only: READ_ONLY_TOOLS only, no writes or run_command
            approval_policy="safe",
            llm_profile=profile_name,
            allow_external_paths=False,
        )
    except Exception as exc:
        log.error("[%s] Read-only agent investigation failed: %s", task_id, exc)
        return {**state, "status": "failed", "error_message": str(exc)}
    finally:
        try:
            delete_ide_session(inv_session_id)
        except Exception:
            pass

    if res.get("error_message") or res.get("status") == "failed":
        err = res.get("error_message") or "Read-only investigation failed"
        log.error("[%s] Read-only agent investigation error: %s", task_id, err)
        return {**state, "status": "failed", "error_message": err}

    agent_budget = res.get("budget") or {}
    if agent_budget.get("tokens_used"):
        budget.tokens_used += int(agent_budget.get("tokens_used", 0))
    if agent_budget.get("usd_spent"):
        budget.usd_spent += float(agent_budget.get("usd_spent", 0.0))

    findings = (res.get("reply") or "").strip()
    log.info("[%s] Read-only agent investigation complete (%d chars)", task_id, len(findings))

    return {
        **state,
        "search_hits": [],
        "ast_context": findings,
        "llm_calls": llm_calls,
    }


# ── Node 3: Synthesize TechnicalSpec ──────────────────────────────────────────

def node_synthesize_spec(state: dict) -> dict:
    if state.get("status") in ("failed", "budget_exceeded"):
        return state  # safety net; graph routing should have skipped this node

    task_id = state["task_id"]
    description = state["description"]
    search_hits = state.get("search_hits", [])
    ast_context = state.get("ast_context", "")
    budget = get_budget(state)
    llm_calls: list = state.get("llm_calls", [])

    # Format search hits compactly
    hits_text = ""
    for h in search_hits[:50]:
        hits_text += f"\n[{h['file']}:{h['line_number']}] {h['text']}"

    messages = [
        {
            "role": "system",
            "content": (
                "You are a senior software architect. "
                "Produce a precise technical specification for fixing the described bug. "
                "Be specific about file paths, line ranges, and implementation steps. "
                "Confidence score: 0.0 (wild guess) to 1.0 (certain root cause identified)."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Bug description:\n{description}\n\n"
                f"Code search results:{hits_text}\n\n"
                f"File structure context:\n{ast_context}\n\n"
                "Generate a TechnicalSpec JSON to fix this bug."
            ),
        },
    ]

    try:
        resp = asyncio.run(
            _router.complete(
                role="ARCHITECT",
                messages=messages,
                response_schema=TechnicalSpec,
                budget=budget,
                profile_name=state.get("llm_profile", "default"),
            )
        )
        llm_calls.append(resp.trace("ARCHITECT").model_dump())
        spec: TechnicalSpec = resp.parsed
        # Ensure task_id is correct
        spec = spec.model_copy(update={"task_id": task_id})

        log.info("[%s] Spec synthesized: confidence=%.2f, files=%d",
                 task_id, spec.confidence_score, len(spec.affected_files))

        return {**state, "technical_spec": spec.model_dump(), "status": "spec_ready", "llm_calls": llm_calls}
    except BudgetExceededError:
        return {**state, "status": "budget_exceeded", "error_message": "Budget exceeded during spec synthesis"}
    except Exception as exc:
        log.error("[%s] synthesize_spec failed: %s", task_id, exc)
        return {**state, "status": "failed", "error_message": str(exc)}


# ── Node 4: Post spec to callback_url ─────────────────────────────────────────

def node_dispatch_spec(state: dict) -> dict:
    task_id = state["task_id"]
    callback_url = state["callback_url"]
    budget = get_budget(state)
    status = state.get("status", "failed")
    llm_calls = state.get("llm_calls", [])

    if status == "spec_ready":
        spec = TechnicalSpec(**state["technical_spec"])
        payload = WebhookPayload(
            event="SPEC_GENERATED",
            task_id=task_id,
            metadata=state.get("metadata", {}),
            technical_spec=spec,
            budget_report=BudgetReport(**budget.summary()),
            llm_calls=[LLMCallSummary(**c) for c in llm_calls],
            trace_id=state.get("trace_id"),
        )
    else:
        event = "BUDGET_EXCEEDED" if status == "budget_exceeded" else "RUN_FAILED"
        payload = WebhookPayload(
            event=event,
            task_id=task_id,
            metadata=state.get("metadata", {}),
            error_message=state.get("error_message"),
            budget_report=BudgetReport(**budget.summary()),
            llm_calls=[LLMCallSummary(**c) for c in llm_calls],
            trace_id=state.get("trace_id"),
        )

    asyncio.run(send_webhook(callback_url, payload))

    # On success, delete checkpoint — job is done, no need to resume
    if status == "spec_ready":
        delete_checkpoint(f"analyze-{task_id}")

    # Cleanup workspace
    try:
        _workspace.cleanup(task_id, state["repo_url"])
    except Exception as exc:
        log.warning("[%s] Workspace cleanup failed: %s", task_id, exc)

    return {**state, "status": status}
