"""Naive baseline: always review again after a fixed number of days (1 day after a failure)."""
from __future__ import annotations

from dataclasses import dataclass, replace

from .base import Rating


@dataclass(frozen=True)
class FixedState:
    due: float = 0.0
    last_review: float | None = None
    reps: int = 0


class FixedIntervalScheduler:
    def __init__(self, interval_days: float = 3.0):
        self.interval = interval_days
        self.name = f"Fixed-{interval_days:g}d"

    def new_state(self) -> FixedState:
        return FixedState()

    def review(self, state: FixedState, rating: Rating, day: float) -> FixedState:
        ivl = 1.0 if Rating(rating) == Rating.AGAIN else self.interval
        return replace(state, due=day + ivl, last_review=day, reps=state.reps + 1)
