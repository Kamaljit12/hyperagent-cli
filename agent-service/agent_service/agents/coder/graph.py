"""
Coder agent LangGraph workflow.

Graph:
  checkout_branch → apply_changes → run_verification
                                        │ passed
                                   commit_and_push → END
                                        │ failed + retries left
                                   self_correct → apply_changes (loop)
                                        │ failed + no retries
                                   commit_and_push (failure path)

Checkpointing: SqliteSaver on /workspaces/checkpoints/agent_checkpoints.db
  thread_id = "execute-{task_id}"
  On retry (failed/stopped job), LangGraph resumes from the last completed node.
  On "Restart from scratch", the caller deletes the checkpoint before invoking.
"""

from langgraph.graph import StateGraph, START, END

from ...config import settings
from ...llm import RunBudget
from ...llm.profile_store import get_or_fallback
from ...schemas.state import initial_state, get_budget
from ...checkpointer import get_checkpointer
from .nodes import (
    node_checkout_branch,
    node_apply_changes,
    node_run_verification,
    node_self_correct,
    node_commit_and_push,
)


def _should_self_correct(state: dict) -> str:
    """Conditional edge after run_verification."""
    exit_code = state.get("test_exit_code", 0)
    budget = get_budget(state)
    status = state.get("status")

    if status in ("failed", "budget_exceeded"):
        return "commit_and_push"

    if exit_code != 0 and budget.retries_used < budget.max_retries:
        return "self_correct"

    return "commit_and_push"


def _build_graph():
    graph = StateGraph(dict)

    graph.add_node("checkout_branch", node_checkout_branch)
    graph.add_node("apply_changes", node_apply_changes)
    graph.add_node("run_verification", node_run_verification)
    graph.add_node("self_correct", node_self_correct)
    graph.add_node("commit_and_push", node_commit_and_push)

    graph.add_edge(START, "checkout_branch")
    graph.add_edge("checkout_branch", "apply_changes")
    graph.add_edge("apply_changes", "run_verification")

    graph.add_conditional_edges(
        "run_verification",
        _should_self_correct,
        {
            "self_correct": "self_correct",
            "commit_and_push": "commit_and_push",
        },
    )

    graph.add_edge("self_correct", "apply_changes")  # retry loop
    graph.add_edge("commit_and_push", END)

    return graph.compile(checkpointer=get_checkpointer())


_coder_graph = _build_graph()


def _resolve_budget(profile_name: str) -> RunBudget:
    profile = get_or_fallback(profile_name)
    if profile and profile.budget:
        return RunBudget(
            max_tokens=profile.budget.max_tokens,
            max_usd=profile.budget.max_usd,
            max_wallclock_seconds=profile.budget.max_wallclock_seconds,
            max_retries=profile.budget.max_retries,
        )
    return RunBudget(
        max_tokens=settings.run_max_tokens,
        max_usd=settings.run_max_usd,
        max_wallclock_seconds=settings.run_max_wallclock_seconds,
        max_retries=settings.run_max_retries,
    )


def run_coder_job(request_data: dict, trace_id: str) -> None:
    """
    Entry point called by the RQ worker.
    If a checkpoint exists for this task_id, LangGraph resumes automatically.
    For a fresh start, the caller must have deleted the checkpoint first.
    """
    thread_id = f"execute-{request_data['task_id']}"
    config = {"configurable": {"thread_id": thread_id}}

    # Resume from checkpoint if an unfinished run exists; otherwise start fresh.
    existing = _coder_graph.get_state(config)
    if existing and existing.values and existing.next:
        _coder_graph.invoke(None, config=config)
        return

    profile_name = request_data.get("llm_profile", "default")
    budget = _resolve_budget(profile_name)

    state = initial_state(
        task_id=request_data["task_id"],
        repo_url=request_data["repo_url"],
        base_branch=request_data.get("base_branch", "main"),
        description=request_data.get("description", ""),
        callback_url=request_data["callback_url"],
        llm_profile=profile_name,
        budget=budget,
        trace_id=trace_id,
        metadata=request_data.get("metadata", {}),
    )

    # Inject the approved spec
    state["technical_spec"] = request_data["technical_spec"]
    state["status"] = "coding"

    _coder_graph.invoke(state, config=config)
