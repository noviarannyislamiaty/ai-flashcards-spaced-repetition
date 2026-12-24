import numpy as np
import pytest

from flashcards.models import Difficulty
from flashcards.scheduling import FixedIntervalScheduler, FSRSLiteScheduler, Rating, SM2Scheduler
from flashcards.simulator import (aggregate, compare, expand_difficulties, next_true_stability,
                                  rating_from_outcome, recall_probability, simulate)

MIX = [Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD] * 20


def test_recall_probability():
    assert recall_probability(0, 3) == 1.0
    assert recall_probability(3, 3) == pytest.approx(0.9)


def test_true_stability_spacing_effect():
    late = next_true_stability(5, 0.5, True, Difficulty.MEDIUM)
    early = next_true_stability(5, 0.95, True, Difficulty.MEDIUM)
    assert late > early > 5
    assert next_true_stability(5, 0.5, False, Difficulty.MEDIUM) == pytest.approx(1.5)


def test_rating_from_outcome():
    rng = np.random.default_rng(0)
    assert rating_from_outcome(False, 0.9, rng) == Rating.AGAIN
    assert rating_from_outcome(True, 0.4, rng) == Rating.HARD
    assert rating_from_outcome(True, 0.75, rng) == Rating.GOOD


def test_simulation_is_reproducible():
    a = simulate(SM2Scheduler(), MIX, days=30, new_per_day=10, seed=3)
    b = simulate(SM2Scheduler(), MIX, days=30, new_per_day=10, seed=3)
    assert a.summary() == b.summary()
    assert np.array_equal(a.reviews_per_day, b.reviews_per_day)


def test_simulation_bookkeeping():
    r = simulate(FSRSLiteScheduler(), MIX, days=30, new_per_day=10, seed=0)
    assert r.introduced == 60
    assert r.total_reviews == r.reviews_per_day.sum()
    assert r.reviews_per_day[0] == 10  # only new cards on day 0
    assert 0 <= r.review_success_rate <= 1
    assert 0 < r.final_retention <= 1
    assert r.total_reviews >= 60


def test_fixed_daily_costs_more_than_adaptive():
    res = compare([SM2Scheduler(), FSRSLiteScheduler(0.9), FixedIntervalScheduler(1)], MIX * 3, days=60,
                  new_per_day=10, seeds=(0, 1))
    load = {k: aggregate(v)["avg_reviews_per_day"] for k, v in res.items()}
    assert load["Fixed-1d"] > 2 * load["SM-2"]
    assert load["Fixed-1d"] > 2 * load["FSRS-lite@0.90"]


def test_fsrs_retention_target_trades_load_for_retention():
    res = compare([FSRSLiteScheduler(0.95), FSRSLiteScheduler(0.8)], MIX * 3, days=60, new_per_day=10,
                  seeds=(0, 1, 2))
    hi, lo = aggregate(res["FSRS-lite@0.95"]), aggregate(res["FSRS-lite@0.80"])
    assert hi["avg_reviews_per_day"] > lo["avg_reviews_per_day"]
    assert hi["mean_retention_last_30d"] > lo["mean_retention_last_30d"]


def test_expand_difficulties_keeps_mix():
    base = [Difficulty.EASY] * 10 + [Difficulty.HARD] * 30
    out = expand_difficulties(base, 2000, seed=1)
    share = sum(d == Difficulty.HARD for d in out) / len(out)
    assert 0.7 < share < 0.8
    with pytest.raises(ValueError):
        expand_difficulties([], 10)


def test_aggregate_has_mean_and_std():
    res = compare([SM2Scheduler()], MIX, days=20, new_per_day=10, seeds=(0, 1))
    agg = aggregate(res["SM-2"])
    assert agg["n_seeds"] == 2
    assert "total_reviews_std" in agg and agg["total_reviews"] > 0
