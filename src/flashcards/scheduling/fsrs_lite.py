"""A compact FSRS-style scheduler.

Uses the FSRS-4.5 functional forms (power forgetting curve, stability/difficulty updates) with a fixed set
of published-style default weights. It is NOT trained on any learner's review history; it is a simplified,
didactic re-implementation intended for comparison with SM-2 in the simulator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .base import Rating

DEFAULT_W = (0.4872, 1.4003, 3.7145, 13.8206, 5.1618, 1.2298, 0.8975, 0.031, 1.6474, 0.1367, 1.0461,
             2.1072, 0.0793, 0.3246, 1.587, 0.2272, 2.8755)
FACTOR = 19.0 / 81.0
DECAY = -0.5


def retrievability(elapsed_days: float, stability: float) -> float:
    """FSRS-4.5 power forgetting curve; equals 0.9 when elapsed == stability."""
    if stability <= 0:
        return 0.0
    return (1.0 + FACTOR * max(elapsed_days, 0.0) / stability) ** DECAY


def interval_for(stability: float, desired_retention: float) -> float:
    return stability / FACTOR * (desired_retention ** (1.0 / DECAY) - 1.0)


@dataclass(frozen=True)
class FSRSState:
    stability: float = 0.0
    difficulty: float = 0.0
    due: float = 0.0
    last_review: float | None = None
    reps: int = 0
    lapses: int = 0


class FSRSLiteScheduler:

    def __init__(self, desired_retention: float = 0.9, weights=DEFAULT_W, max_interval: float = 365.0):
        if not 0.5 < desired_retention < 1.0:
            raise ValueError("desired_retention must be in (0.5, 1.0)")
        self.r = desired_retention
        self.w = weights
        self.max_interval = max_interval
        self.name = f"FSRS-lite@{desired_retention:.2f}"

    def new_state(self) -> FSRSState:
        return FSRSState()

    def _init_difficulty(self, g: int) -> float:
        return min(max(self.w[4] - (g - 3) * self.w[5], 1.0), 10.0)

    def _next_difficulty(self, d: float, g: int) -> float:
        d2 = d - self.w[6] * (g - 3)
        d2 = self.w[7] * self._init_difficulty(3) + (1 - self.w[7]) * d2  # mean reversion
        return min(max(d2, 1.0), 10.0)

    def _recall_stability(self, d: float, s: float, r: float, g: int) -> float:
        hard = self.w[15] if g == Rating.HARD else 1.0
        easy = self.w[16] if g == Rating.EASY else 1.0
        return s * (1 + math.exp(self.w[8]) * (11 - d) * s ** (-self.w[9]) * (math.exp(self.w[10] * (1 - r)) - 1)
                    * hard * easy)

    def _forget_stability(self, d: float, s: float, r: float) -> float:
        new_s = self.w[11] * d ** (-self.w[12]) * ((s + 1) ** self.w[13] - 1) * math.exp(self.w[14] * (1 - r))
        return min(new_s, s)

    def review(self, state: FSRSState, rating: Rating, day: float) -> FSRSState:
        g = int(Rating(rating))
        if state.reps == 0:
            s = self.w[g - 1]
            d = self._init_difficulty(g)
            lapses = state.lapses + (1 if g == Rating.AGAIN else 0)
        else:
            elapsed = day - (state.last_review if state.last_review is not None else day)
            r = retrievability(elapsed, state.stability)
            d = self._next_difficulty(state.difficulty, g)
            if g == Rating.AGAIN:
                s = self._forget_stability(state.difficulty, state.stability, r)
                lapses = state.lapses + 1
            else:
                s = self._recall_stability(state.difficulty, state.stability, r, g)
                lapses = state.lapses
        s = max(s, 0.1)
        ivl = min(max(1.0, round(interval_for(s, self.r))), self.max_interval)
        return replace(state, stability=round(s, 4), difficulty=round(d, 4), due=day + ivl, last_review=day,
                       reps=state.reps + 1, lapses=lapses)
