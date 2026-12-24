"""Classic SuperMemo-2 (SM-2) algorithm (Wozniak, 1987/1990)."""
from __future__ import annotations

from dataclasses import dataclass, replace

from .base import Rating

# 4-button rating -> SM-2 quality grade 0..5
RATING_TO_QUALITY = {Rating.AGAIN: 1, Rating.HARD: 3, Rating.GOOD: 4, Rating.EASY: 5}


@dataclass(frozen=True)
class SM2State:
    easiness: float = 2.5
    repetitions: int = 0
    interval: float = 0.0
    due: float = 0.0
    lapses: int = 0
    last_review: float | None = None


def sm2_update(state: SM2State, quality: int, day: float) -> SM2State:
    """Apply one SM-2 review with quality q in 0..5 on `day`."""
    if not 0 <= quality <= 5:
        raise ValueError("SM-2 quality must be in 0..5")
    ef = state.easiness + (0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02))
    ef = max(1.3, ef)
    if quality < 3:
        reps, interval, lapses = 0, 1.0, state.lapses + 1
    else:
        reps = state.repetitions + 1
        lapses = state.lapses
        if reps == 1:
            interval = 1.0
        elif reps == 2:
            interval = 6.0
        else:
            interval = float(round(state.interval * ef))
    return replace(state, easiness=round(ef, 4), repetitions=reps, interval=interval, due=day + interval,
                   lapses=lapses, last_review=day)


class SM2Scheduler:
    name = "SM-2"

    def new_state(self) -> SM2State:
        return SM2State()

    def review(self, state: SM2State, rating: Rating, day: float) -> SM2State:
        return sm2_update(state, RATING_TO_QUALITY[Rating(rating)], day)
