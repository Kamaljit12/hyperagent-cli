from typing import Optional, Literal
from pydantic import BaseModel, Field
from ..llm.budget import RunBudget
from ..llm.router import LLMCallTrace


class FileModificationPlan(BaseModel):
    file_path: str
    target_symbol: Optional[str] = None
    change_type: Literal["modify", "create", "delete"]
    rationale: str
    implementation_instructions: str


class TechnicalSpec(BaseModel):
    task_id: str
    root_cause_summary: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    affected_files: list[str]
    modification_plan: list[FileModificationPlan]
    verification_commands: list[str]
    risk_notes: Optional[str] = None


class AgentWorkflowState(dict):
    """
    LangGraph state — TypedDict-style but as a plain dict subclass
    so LangGraph can merge partial updates from each node.

    Keys:
      task_id, repo_url, base_branch, description, callback_url,
      workspace_path, llm_profile, search_hits, ast_context,
      technical_spec, feature_branch, applied_diffs,
      test_stdout, test_stderr, test_exit_code,
      budget, llm_calls, trace_id,
      status, error_message
    """
    pass


def get_budget(state: dict) -> RunBudget:
    """Return RunBudget from state, coercing from dict if deserialized from checkpoint."""
    budget = state["budget"]
    if isinstance(budget, dict):
        budget = RunBudget.model_validate(budget)
        state["budget"] = budget
    return budget


def initial_state(
    task_id: str,
    repo_url: str,
    base_branch: str,
    description: str,
    callback_url: str,
    llm_profile: str,
    budget: RunBudget,
    trace_id: str,
    metadata: dict,
) -> dict:
    return {
        "task_id": task_id,
        "repo_url": repo_url,
        "base_branch": base_branch,
        "description": description,
        "callback_url": callback_url,
        "llm_profile": llm_profile,
        "metadata": metadata,
        "workspace_path": "",
        "search_hits": [],
        "ast_context": "",
        "technical_spec": None,
        "feature_branch": None,
        "applied_diffs": [],
        "test_stdout": "",
        "test_stderr": "",
        "test_exit_code": None,
        "budget": budget,
        "llm_calls": [],
        "trace_id": trace_id,
        "status": "queued",
        "error_message": None,
    }
