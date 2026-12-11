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
    turn_tokens_used: int = 0
    turn_usd_spent: float = 0.0
    per_turn_tracking: bool = False
    retries_used: int = 0
    started_at: float = Field(default_factory=time.monotonic)
    session_started_at: float = Field(default_factory=time.time)

    def refresh_turn_timer(self, *, min_wallclock_seconds: int = 86400) -> None:
        """Reset monotonic turn timer (safe across restarts) and ensure >= 24h interactive limit."""
        self.started_at = time.monotonic()
        if self.max_wallclock_seconds < min_wallclock_seconds:
            self.max_wallclock_seconds = min_wallclock_seconds

    def begin_new_turn(
        self,
        *,
        fresh_limits: "RunBudget | None" = None,
        min_wallclock_seconds: int = 86400,
    ) -> None:
        """Start a fresh per-turn allowance while keeping cumulative session totals."""
        if fresh_limits is not None:
            self.max_tokens = fresh_limits.max_tokens
            self.max_usd = fresh_limits.max_usd
            self.max_retries = fresh_limits.max_retries
        self.per_turn_tracking = True
        self.turn_tokens_used = 0
        self.turn_usd_spent = 0.0
        self.retries_used = 0
        self.refresh_turn_timer(min_wallclock_seconds=min_wallclock_seconds)

    def check_not_exceeded(self) -> None:
        elapsed = time.monotonic() - self.started_at
        active_tokens = self.turn_tokens_used if self.per_turn_tracking else self.tokens_used
        active_usd = self.turn_usd_spent if self.per_turn_tracking else self.usd_spent
        if active_tokens >= self.max_tokens:
            raise BudgetExceededError(
                f"token limit reached ({active_tokens}/{self.max_tokens})"
            )
        if active_usd >= self.max_usd:
            raise BudgetExceededError(
                f"cost limit reached (${active_usd:.4f}/${self.max_usd})"
            )
        if elapsed >= self.max_wallclock_seconds:
            raise BudgetExceededError(
                f"time limit reached ({elapsed:.0f}s/{self.max_wallclock_seconds}s)"
            )

    def record_call(self, tokens: int, cost_usd: float) -> None:
        self.tokens_used += tokens
        self.usd_spent += cost_usd
        self.turn_tokens_used += tokens
        self.turn_usd_spent += cost_usd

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
