from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .budget import BudgetExceededError, RunBudget
    from .router import LLMCallTrace, LLMResponse, LLMRouter, Role

__all__ = [
    "LLMRouter",
    "LLMResponse",
    "LLMCallTrace",
    "Role",
    "RunBudget",
    "BudgetExceededError",
]


def __getattr__(name: str):
    if name in ("LLMRouter", "LLMResponse", "LLMCallTrace", "Role"):
        from . import router

        return getattr(router, name)
    if name in ("RunBudget", "BudgetExceededError"):
        from . import budget

        return getattr(budget, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
