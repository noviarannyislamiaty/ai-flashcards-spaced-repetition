"""Review simulator: synthetic learners study a deck under different schedulers.

The *ground-truth* learner model is deliberately different from every scheduler's internal model, so no
scheduler is graded on its own assumptions:

* every card has a hidden memory stability S (days); recall probability after t days is p = 0.9 ** (t / S)
* initial S and first-exposure success depend on the card's difficulty tag (plus log-normal noise)
* a successful review multiplies S by 1 + f_d * (8 * (1 - p) + 0.1): reviewing when memory is weaker
  gives a larger boost (spacing effect); a failure shrinks S to 30 %.

This is a toy model for comparing schedulers, not a validated cognitive model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .models import Difficulty
from .scheduling.base import Rating

INITIAL_STABILITY = {Difficulty.EASY: 2.0, Difficulty.MEDIUM: 1.0, Difficulty.HARD: 0.5}
FIRST_SUCCESS = {Difficulty.EASY: 0.7, Difficulty.MEDIUM: 0.5, Difficulty.HARD: 0.3}
GROWTH = {Difficulty.EASY: 1.3, Difficulty.MEDIUM: 1.0, Difficulty.HARD: 0.7}
MAX_STABILITY = 3650.0


def recall_probability(elapsed: float, stability: float) -> float:
    return float(0.9 ** (max(elapsed, 0.0) / stability))


def next_true_stability(stability: float, p: float, success: bool, difficulty: Difficulty) -> float:
    if success:
        return min(stability * (1.0 + GROWTH[difficulty] * (8.0 * (1.0 - p) + 0.1)), MAX_STABILITY)
    return max(0.3, stability * 0.3)


def rating_from_outcome(success: bool, p: float, rng: np.random.Generator) -> Rating:
    if not success:
        return Rating.AGAIN
    if p < 0.6:
        return Rating.HARD
    if p > 0.9 and rng.random() < 0.3:
        return Rating.EASY
    return Rating.GOOD


@dataclass
class SimResult:
    scheduler: str
    days: int
    reviews_per_day: np.ndarray
    retention_per_day: np.ndarray  # mean true recall prob. over introduced cards, start of next day
    successes: int
    total_reviews: int
    final_retention: float
    introduced: int
    extra: dict = field(default_factory=dict)

    @property
    def avg_reviews_per_day(self) -> float:
        return float(self.reviews_per_day.mean())

    @property
    def review_success_rate(self) -> float:
        return self.successes / self.total_reviews if self.total_reviews else 0.0

    def mean_retention_last(self, n_days: int = 30) -> float:
        return float(self.retention_per_day[-n_days:].mean())

    def summary(self) -> dict:
        return {
            "scheduler": self.scheduler,
            "total_reviews": int(self.total_reviews),
            "avg_reviews_per_day": round(self.avg_reviews_per_day, 2),
            "peak_reviews_per_day": int(self.reviews_per_day.max()),
            "review_success_rate": round(self.review_success_rate, 4),
            "mean_retention_last_30d": round(self.mean_retention_last(30), 4),
            "final_retention": round(self.final_retention, 4),
            "reviews_per_card": round(self.total_reviews / max(self.introduced, 1), 2),
        }


def simulate(scheduler, difficulties: list[Difficulty], days: int = 90, new_per_day: int = 20,
             seed: int = 0) -> SimResult:
    """Simulate one learner studying `len(difficulties)` cards for `days` days."""
    rng = np.random.default_rng(seed)
    n = len(difficulties)
    true_s = np.array([INITIAL_STABILITY[d] for d in difficulties]) * rng.lognormal(0.0, 0.3, size=n)
    last_seen = np.full(n, np.nan)
    states = [None] * n
    due = np.full(n, np.inf)
    reviews = np.zeros(days, dtype=int)
    retention = np.zeros(days)
    successes = 0
    next_new = 0
    for day in range(days):
        due_idx = [i for i in np.flatnonzero(due <= day)]
        new_idx = list(range(next_new, min(next_new + new_per_day, n)))
        next_new += len(new_idx)
        for i in due_idx + new_idx:
            d = difficulties[i]
            if states[i] is None:
                states[i] = scheduler.new_state()
                p = FIRST_SUCCESS[d]
                success = bool(rng.random() < p)
                # first exposure: card is studied, hidden stability starts from its initial value
                if not success:
                    true_s[i] = max(0.3, true_s[i] * 0.6)
            else:
                p = recall_probability(day - last_seen[i], true_s[i])
                success = bool(rng.random() < p)
                true_s[i] = next_true_stability(true_s[i], p, success, d)
            rating = rating_from_outcome(success, p, rng)
            states[i] = scheduler.review(states[i], rating, float(day))
            due[i] = states[i].due
            last_seen[i] = day
            successes += int(success)
            reviews[day] += 1
        seen = ~np.isnan(last_seen)
        if seen.any():
            elapsed = (day + 1) - last_seen[seen]
            retention[day] = float(np.mean(0.9 ** (elapsed / true_s[seen])))
    seen = ~np.isnan(last_seen)
    final = float(np.mean(0.9 ** ((days - last_seen[seen]) / true_s[seen]))) if seen.any() else 0.0
    return SimResult(scheduler=scheduler.name, days=days, reviews_per_day=reviews, retention_per_day=retention,
                     successes=successes, total_reviews=int(reviews.sum()), final_retention=final,
                     introduced=int(seen.sum()))


def expand_difficulties(difficulties: list[Difficulty], n_cards: int, seed: int = 0) -> list[Difficulty]:
    """Sample a larger synthetic deck that keeps the difficulty mix of a generated deck."""
    if not difficulties:
        raise ValueError("need at least one card")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(difficulties), size=n_cards)
    return [difficulties[i] for i in idx]


def compare(schedulers: list, difficulties: list[Difficulty], days: int = 90, new_per_day: int = 20,
            seeds=(0, 1, 2, 3, 4)) -> dict[str, list[SimResult]]:
    out: dict[str, list[SimResult]] = {}
    for sched in schedulers:
        out[sched.name] = [simulate(sched, difficulties, days, new_per_day, seed=s) for s in seeds]
    return out


def aggregate(results: list[SimResult]) -> dict:
    """Mean and std of the summary metrics over seeds."""
    rows = [r.summary() for r in results]
    agg = {"scheduler": rows[0]["scheduler"], "n_seeds": len(rows)}
    for key in rows[0]:
        if key == "scheduler":
            continue
        vals = np.array([r[key] for r in rows], dtype=float)
        agg[key] = round(float(vals.mean()), 4)
        agg[key + "_std"] = round(float(vals.std(ddof=0)), 4)
    return agg
