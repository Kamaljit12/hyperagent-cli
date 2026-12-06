"""
Coder agent LangGraph nodes.

Graph:
  checkout_branch â†’ apply_changes â†’ run_verification
                                        â†“ pass
                                   commit_and_push
                                        â†“ fail (retries left)
                                   self_correct â†’ apply_changes (loop)
                                        â†“ fail (no retries)
                                   commit_and_push (failure path)
"""

import asyncio
import logging
import re
from pathlib import Path

from ...checkpointer import delete_checkpoint
from ...config import settings
from ...llm import LLMRouter, RunBudget, BudgetExceededError
from ...schemas.state import TechnicalSpec, FileModificationPlan, get_budget
from ...schemas.webhooks import WebhookPayload, BudgetReport, LLMCallSummary
from ...tools import (
    create_branch, get_diff, commit_all, push_branch, diff_summary,
    replace_lines, create_file, delete_file, read_file,
    extract_symbols, read_lines,
    verify_all,
)
from ...webhook import send_webhook
from ...workspace import WorkspaceManager

log = logging.getLogger(__name__)

_router = LLMRouter()
_workspace = WorkspaceManager()


def _branch_name(task_id: str, spec: TechnicalSpec) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", spec.root_cause_summary.lower())[:40].strip("-")
    return f"fix/{task_id}-{slug}"


# â”€â”€ Node 1: Create feature branch â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def node_checkout_branch(state: dict) -> dict:
    if state.get("status") == "failed":
        return state

    task_id = state["task_id"]
    repo_url = state["repo_url"]
    base_branch = state["base_branch"]
    spec = TechnicalSpec(**state["technical_spec"])

    try:
        # Workspace was cleaned after Architect â€” set it up again
        repo_path = _workspace.setup(task_id, repo_url, base_branch)
        branch = _branch_name(task_id, spec)
        create_branch(repo_path, branch, base_branch)

        log.info("[%s] Checked out branch %s", task_id, branch)
        return {**state, "workspace_path": str(repo_path), "feature_branch": branch, "status": "coding"}
    except Exception as exc:
        log.error("[%s] checkout_branch failed: %s", task_id, exc)
        return {**state, "status": "failed", "error_message": str(exc)}


# â”€â”€ Node 2: Apply changes from spec â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _safe_repo_path(repo_path: str, file_path: str) -> Path:
    """Resolve file_path inside repo_path and block path traversal."""
    root = Path(repo_path).resolve()
    target = (root / file_path).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Unsafe file path outside repository: {file_path}")
    return target


def node_apply_changes(state: dict) -> dict:
    if state.get("status") in ("failed", "budget_exceeded"):
        return state

    task_id = state["task_id"]
    repo_path = state["workspace_path"]
    spec = TechnicalSpec(**state["technical_spec"])
    budget = get_budget(state)
    llm_calls: list = state.get("llm_calls", [])
    applied_diffs: list = state.get("applied_diffs", [])

    for plan in spec.modification_plan:
        try:
            fp = _safe_repo_path(repo_path, plan.file_path)
            if plan.change_type == "delete":
                delete_file(fp)
                applied_diffs.append(f"DELETED {plan.file_path}")
                continue

            if plan.change_type == "create":
                # Ask LLM to generate new file content
                content = _generate_file_content(
                    task_id, plan, spec, repo_path, budget, llm_calls,
                    profile_name=state.get("llm_profile", "default"),
                )
                create_file(fp, content)
                applied_diffs.append(f"CREATED {plan.file_path}")
                continue

            # modify: read current content, ask LLM for the patch
            current_source = read_file(fp) if fp.exists() else ""
            new_content = _generate_modification(
                task_id, plan, current_source, spec, budget, llm_calls,
                profile_name=state.get("llm_profile", "default"),
            )
            # Find the target symbol's line range if specified
            if plan.target_symbol:
                symbols = extract_symbols(str(fp))
                target = next((s for s in symbols if s.name == plan.target_symbol), None)
                if target:
                    replace_lines(fp, target.start_line, target.end_line, new_content)
                else:
                    # Symbol not found â€” rewrite whole file
                    create_file(fp, new_content)
            else:
                create_file(fp, new_content)

            applied_diffs.append(f"MODIFIED {plan.file_path}")
            log.info("[%s] Applied change to %s", task_id, plan.file_path)

        except BudgetExceededError:
            return {**state, "status": "budget_exceeded", "error_message": "Budget exceeded during apply"}
        except Exception as exc:
            log.error("[%s] Failed to apply change to %s: %s", task_id, plan.file_path, exc)
            return {**state, "status": "failed", "error_message": f"Apply failed: {exc}"}

    return {**state, "applied_diffs": applied_diffs, "llm_calls": llm_calls}


def _generate_modification(
    task_id: str,
    plan: FileModificationPlan,
    current_source: str,
    spec: TechnicalSpec,
    budget: RunBudget,
    llm_calls: list,
    profile_name: str = "default",
) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert software engineer. "
                "Return ONLY the complete replacement code for the specified section. "
                "No explanations, no markdown fences, no comments unless they were in the original."
            ),
        },
        {
            "role": "user",
            "content": (
                f"File: {plan.file_path}\n"
                f"Root cause: {spec.root_cause_summary}\n"
                f"Rationale: {plan.rationale}\n"
                f"Instructions: {plan.implementation_instructions}\n\n"
                f"Current file content:\n{current_source}\n\n"
                + (f"Modify only the symbol: {plan.target_symbol}\n" if plan.target_symbol else "")
                + "Return the complete replacement code."
            ),
        },
    ]

    resp = asyncio.run(
        _router.complete(role="CODER", messages=messages, budget=budget, profile_name=profile_name)
    )
    llm_calls.append(resp.trace("CODER").model_dump())
    return resp.content.strip()


def _generate_file_content(
    task_id: str,
    plan: FileModificationPlan,
    spec: TechnicalSpec,
    repo_path: str,
    budget: RunBudget,
    llm_calls: list,
    profile_name: str = "default",
) -> str:
    messages = [
        {
            "role": "system",
            "content": "You are an expert software engineer. Return ONLY the complete new file content.",
        },
        {
            "role": "user",
            "content": (
                f"Create new file: {plan.file_path}\n"
                f"Root cause context: {spec.root_cause_summary}\n"
                f"Instructions: {plan.implementation_instructions}\n\n"
                "Return the complete file content."
            ),
        },
    ]

    resp = asyncio.run(
        _router.complete(role="CODER", messages=messages, budget=budget, profile_name=profile_name)
    )
    llm_calls.append(resp.trace("CODER").model_dump())
    return resp.content.strip()


# â”€â”€ Node 3: Run verification commands â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def node_run_verification(state: dict) -> dict:
    if state.get("status") in ("failed", "budget_exceeded"):
        return state

    task_id = state["task_id"]
    repo_path = state["workspace_path"]
    spec = TechnicalSpec(**state["technical_spec"])

    results = verify_all(repo_path, spec.verification_commands)

    stdout = "\n".join(r.stdout for r in results)
    stderr = "\n".join(r.stderr for r in results)
    # Skipped commands (exit_code == -2, not in allowlist) are not test failures.
    exit_code = next((r.exit_code for r in results if not r.passed and r.exit_code != -2), 0)

    log.info("[%s] Verification exit_code=%d", task_id, exit_code)
    return {**state, "test_stdout": stdout, "test_stderr": stderr, "test_exit_code": exit_code, "status": "verifying"}


# â”€â”€ Node 4: Self-correct on test failure â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def node_self_correct(state: dict) -> dict:
    if state.get("status") in ("failed", "budget_exceeded"):
        return state

    task_id = state["task_id"]
    repo_path = state["workspace_path"]
    spec = TechnicalSpec(**state["technical_spec"])
    budget = get_budget(state)
    llm_calls: list = state.get("llm_calls", [])

    try:
        budget.record_retry()
    except BudgetExceededError as exc:
        return {**state, "status": "budget_exceeded", "error_message": str(exc)}

    current_diff = get_diff(repo_path)
    stderr = state.get("test_stderr", "")

    messages = [
        {
            "role": "system",
            "content": (
                "You are a debugging expert. "
                "Given a test failure and the current diff, identify what went wrong "
                "and produce a corrected technical spec modification plan."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Test failure stderr:\n{stderr[:3000]}\n\n"
                f"Current diff:\n{current_diff[:3000]}\n\n"
                f"Original instructions:\n{spec.root_cause_summary}\n\n"
                "Describe what needs to change to fix the test failure. "
                "Return as plain text instructions."
            ),
        },
    ]

    try:
        resp = asyncio.run(
            _router.complete(role="SELF_CORRECT", messages=messages, budget=budget,
                             profile_name=state.get("llm_profile", "default"))
        )
        llm_calls.append(resp.trace("SELF_CORRECT").model_dump())
        correction = resp.content

        # Inject correction into the spec's first modification plan instruction
        updated_plans = []
        for i, plan in enumerate(spec.modification_plan):
            if i == 0:
                updated_plan = plan.model_copy(update={
                    "implementation_instructions": (
                        f"{plan.implementation_instructions}\n\n"
                        f"CORRECTION NEEDED:\n{correction}"
                    )
                })
                updated_plans.append(updated_plan)
            else:
                updated_plans.append(plan)

        updated_spec = spec.model_copy(update={"modification_plan": updated_plans})

        log.info("[%s] Self-correcting (retry %d)", task_id, budget.retries_used)
        return {**state, "technical_spec": updated_spec.model_dump(), "llm_calls": llm_calls, "status": "coding"}
    except BudgetExceededError:
        return {**state, "status": "budget_exceeded", "error_message": "Budget exceeded during self-correct"}
    except Exception as exc:
        return {**state, "status": "failed", "error_message": f"Self-correct failed: {exc}"}


# â”€â”€ Node 5: Commit, push, and notify â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def node_commit_and_push(state: dict) -> dict:
    task_id = state["task_id"]
    repo_path = state["workspace_path"]
    repo_url = state["repo_url"]
    callback_url = state["callback_url"]
    branch = state.get("feature_branch", "")
    budget = get_budget(state)
    llm_calls: list = state.get("llm_calls", [])
    status = state.get("status")
    test_exit_code = state.get("test_exit_code")

    final_status = "completed" if (test_exit_code == 0) else "failed"
    commit_sha = ""
    diff = ""

    if branch and status not in ("failed", "budget_exceeded"):
        try:
            spec = TechnicalSpec(**state["technical_spec"])
            msg = (
                f"fix({task_id}): {spec.root_cause_summary[:60]}\n\n"
                f"Automated fix via agent-service\n"
                f"Task: {task_id}"
            )
            commit_sha = commit_all(repo_path, msg)
            diff = diff_summary(repo_path)
            push_branch(repo_path, branch, settings.github_token, repo_url)
            log.info("[%s] Pushed branch %s @ %s", task_id, branch, commit_sha[:8])
        except Exception as exc:
            log.error("[%s] commit/push failed: %s", task_id, exc)
            final_status = "failed"
            state["error_message"] = str(exc)

    # Send webhook
    if final_status == "completed":
        payload = WebhookPayload(
            event="PR_READY",
            task_id=task_id,
            metadata=state.get("metadata", {}),
            branch_name=branch,
            commit_sha=commit_sha,
            diff_summary=diff,
            test_report=state.get("test_stdout", "")[-2000:],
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
            test_report=state.get("test_stderr", "")[-2000:],
            budget_report=BudgetReport(**budget.summary()),
            llm_calls=[LLMCallSummary(**c) for c in llm_calls],
            trace_id=state.get("trace_id"),
        )

    asyncio.run(
        send_webhook(callback_url, payload)
    )

    # On success, delete checkpoint — job is done, no need to resume
    if final_status == "completed":
        delete_checkpoint(f"execute-{task_id}")

    # Cleanup
    try:
        _workspace.cleanup(task_id, repo_url)
    except Exception as exc:
        log.warning("[%s] Workspace cleanup failed: %s", task_id, exc)

    return {**state, "status": final_status}

