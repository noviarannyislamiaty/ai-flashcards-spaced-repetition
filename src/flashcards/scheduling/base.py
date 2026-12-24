from __future__ import annotations

from enum import IntEnum
from typing import Any, Protocol


class Rating(IntEnum):
    """Four-button rating used by the review UI (same buttons as most SRS apps)."""
    AGAIN = 1
    HARD = 2
    GOOD = 3
    EASY = 4


class Scheduler(Protocol):
    name: str

    def new_state(self) -> Any: ...

    def review(self, state: Any, rating: Rating, day: float) -> Any:
        """Return the updated state; state.due is the next review day."""
        ...
