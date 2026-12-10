import time
from pydantic import BaseModel, Field


class BudgetExceededError(Exception):
    def __init__(self, reason: str):
        super().__init__(f"Run budget exceeded: {reason}")
        self.reason = reason


class RunBudget(BaseModel):
    max_tokens: int
    max_usd: float
    max_wallclock_seconds: int
    max_retries: int

    tokens_used: int = 0
    usd_spent: float = 0.0
    retries_used: int = 0
    started_at: float = Field(default_factory=time.monotonic)
    session_started_at: float = Field(default_factory=time.time)

    def refresh_turn_timer(self, *, min_wallclock_seconds: int = 86400) -> None:
        """Reset monotonic turn timer (safe across restarts) and ensure >= 24h interactive limit."""
        self.started_at = time.monotonic()
        if self.max_wallclock_seconds < min_wallclock_seconds:
            self.max_wallclock_seconds = min_wallclock_seconds

    def check_not_exceeded(self) -> None:
        elapsed = time.monotonic() - self.started_at
        if self.tokens_used >= self.max_tokens:
            raise BudgetExceededError(
                f"token limit reached ({self.tokens_used}/{self.max_tokens})"
            )
        if self.usd_spent >= self.max_usd:
            raise BudgetExceededError(
                f"cost limit reached (${self.usd_spent:.4f}/${self.max_usd})"
            )
        if elapsed >= self.max_wallclock_seconds:
            raise BudgetExceededError(
                f"time limit reached ({elapsed:.0f}s/{self.max_wallclock_seconds}s)"
            )

    def record_call(self, tokens: int, cost_usd: float) -> None:
        self.tokens_used += tokens
        self.usd_spent += cost_usd

    def record_retry(self) -> None:
        self.retries_used += 1
        if self.retries_used > self.max_retries:
            raise BudgetExceededError(
                f"retry limit reached ({self.retries_used}/{self.max_retries})"
            )

    def summary(self) -> dict:
        return {
            "tokens_used": self.tokens_used,
            "usd_spent": round(self.usd_spent, 6),
            "elapsed_seconds": round(time.monotonic() - self.started_at, 1),
            "retries_used": self.retries_used,
        }
