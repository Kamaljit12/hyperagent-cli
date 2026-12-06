"""
Architect agent LangGraph workflow.

Graph: prepare_repo → investigate_code → synthesize_spec → dispatch_spec

Checkpointing: SqliteSaver on /workspaces/checkpoints/agent_checkpoints.db
  thread_id = "analyze-{task_id}"
  On retry (failed/stopped job), LangGraph resumes from the last completed node.
  On "Restart from scratch", the caller deletes the checkpoint before invoking.
"""

from langgraph.graph import StateGraph, START, END

from ...config import settings
from ...llm import RunBudget
from ...llm.profile_store import get_or_fallback
from ...schemas.state import initial_state
from ...checkpointer import get_checkpointer
from .nodes import (
    node_prepare_repo,
    node_investigate_code,
    node_synthesize_spec,
    node_dispatch_spec,
)


def _route(state: dict) -> str:
    """Route to dispatch_spec immediately on failure, skipping remaining work nodes."""
    return "abort" if state.get("status") in ("failed", "budget_exceeded") else "continue"


def _build_graph():
    graph = StateGraph(dict)

    graph.add_node("prepare_repo", node_prepare_repo)
    graph.add_node("investigate_code", node_investigate_code)
    graph.add_node("synthesize_spec", node_synthesize_spec)
    graph.add_node("dispatch_spec", node_dispatch_spec)

    graph.add_edge(START, "prepare_repo")
    graph.add_conditional_edges("prepare_repo", _route, {
        "continue": "investigate_code",
        "abort": "dispatch_spec",
    })
    graph.add_conditional_edges("investigate_code", _route, {
        "continue": "synthesize_spec",
        "abort": "dispatch_spec",
    })
    graph.add_edge("synthesize_spec", "dispatch_spec")
    graph.add_edge("dispatch_spec", END)

    return graph.compile(checkpointer=get_checkpointer())


_architect_graph = _build_graph()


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


def run_architect_job(request_data: dict, trace_id: str) -> None:
    """
    Entry point called by the RQ worker.
    Builds initial state and runs the full architect graph.
    If a checkpoint exists for this task_id, LangGraph resumes automatically.
    """
    thread_id = f"analyze-{request_data['task_id']}"
    config = {"configurable": {"thread_id": thread_id}}

    # Resume from checkpoint if an unfinished run exists; otherwise start fresh.
    existing = _architect_graph.get_state(config)
    if existing and existing.values and existing.next:
        _architect_graph.invoke(None, config=config)
        return

    profile_name = request_data.get("llm_profile", "default")
    budget = _resolve_budget(profile_name)

    state = initial_state(
        task_id=request_data["task_id"],
        repo_url=request_data["repo_url"],
        base_branch=request_data.get("base_branch", "main"),
        description=request_data["description"],
        callback_url=request_data["callback_url"],
        llm_profile=profile_name,
        budget=budget,
        trace_id=trace_id,
        metadata=request_data.get("metadata", {}),
    )

    _architect_graph.invoke(state, config=config)
