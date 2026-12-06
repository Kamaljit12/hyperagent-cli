from typing import Optional, Literal
from pydantic import BaseModel
from .state import TechnicalSpec


WebhookEvent = Literal[
    "SPEC_GENERATED",
    "PATCH_APPLIED",
    "VERIFICATION_FAILED",
    "BUDGET_EXCEEDED",
    "PR_READY",
    "RUN_FAILED",
]


class BudgetReport(BaseModel):
    tokens_used: int
    usd_spent: float
    elapsed_seconds: float
    retries_used: int


class LLMCallSummary(BaseModel):
    role: str
    model_used: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: int
    fell_back: bool


class WebhookPayload(BaseModel):
    """
    Signed payload posted to callback_url after every significant agent lifecycle event.
    Your app verifies the X-Agent-Signature header, then handles event as needed.
    """
    event: WebhookEvent
    task_id: str
    metadata: dict = {}                     # echoed back from the original request

    # Architect outputs
    technical_spec: Optional[TechnicalSpec] = None

    # Coder outputs
    branch_name: Optional[str] = None
    commit_sha: Optional[str] = None
    diff_summary: Optional[str] = None
    test_report: Optional[str] = None

    # Failure info
    error_message: Optional[str] = None

    # Observability
    budget_report: Optional[BudgetReport] = None
    llm_calls: list[LLMCallSummary] = []
    trace_id: Optional[str] = None
