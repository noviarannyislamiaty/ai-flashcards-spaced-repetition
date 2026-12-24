import pytest

from flashcards.scheduling import FixedIntervalScheduler, FSRSLiteScheduler, Rating, SM2Scheduler
from flashcards.scheduling.fsrs_lite import interval_for, retrievability
from flashcards.scheduling.sm2 import SM2State, sm2_update


def test_sm2_canonical_intervals():
    s = SM2State()
    s = sm2_update(s, 4, 0)
    assert (s.repetitions, s.interval, s.due) == (1, 1.0, 1.0)
    s = sm2_update(s, 4, 1)
    assert (s.repetitions, s.interval, s.due) == (2, 6.0, 7.0)
    s = sm2_update(s, 4, 7)
    assert s.interval == round(6 * 2.5)  # EF stays 2.5 for q=4


def test_sm2_easiness_formula():
    assert sm2_update(SM2State(), 5, 0).easiness == pytest.approx(2.6)
    assert sm2_update(SM2State(), 3, 0).easiness == pytest.approx(2.36)
    assert sm2_update(SM2State(), 0, 0).easiness == pytest.approx(1.7)


def test_sm2_easiness_floor():
    s = SM2State()
    for d in range(20):
        s = sm2_update(s, 0, d)
    assert s.easiness == 1.3


def test_sm2_failure_resets_and_counts_lapse():
    s = SM2State()
    for d, q in [(0, 4), (1, 4), (7, 4)]:
        s = sm2_update(s, q, d)
    s = sm2_update(s, 1, 22)
    assert (s.repetitions, s.interval, s.lapses) == (0, 1.0, 1)


def test_sm2_rejects_bad_quality():
    with pytest.raises(ValueError):
        sm2_update(SM2State(), 6, 0)


def test_sm2_scheduler_rating_mapping():
    sch = SM2Scheduler()
    assert sch.review(sch.new_state(), Rating.AGAIN, 0).lapses == 1
    assert sch.review(sch.new_state(), Rating.EASY, 0).easiness == pytest.approx(2.6)


def test_retrievability_curve():
    assert retrievability(0, 5) == pytest.approx(1.0)
    assert retrievability(5, 5) == pytest.approx(0.9)
    assert retrievability(10, 5) < retrievability(5, 5)
    assert retrievability(3, 0) == 0.0


@pytest.mark.parametrize("r", [0.8, 0.9, 0.95])
def test_interval_inverts_retrievability(r):
    s = 7.3
    assert retrievability(interval_for(s, r), s) == pytest.approx(r)


def test_fsrs_first_rating_sets_initial_stability():
    sch = FSRSLiteScheduler()
    s = [sch.review(sch.new_state(), g, 0).stability for g in Rating]
    assert s == sorted(s) and s[0] == pytest.approx(0.4872)


def test_fsrs_success_grows_and_failure_shrinks_stability():
    sch = FSRSLiteScheduler()
    st = sch.review(sch.new_state(), Rating.GOOD, 0)
    good = sch.review(st, Rating.GOOD, st.due)
    again = sch.review(good, Rating.AGAIN, good.due)
    assert good.stability > st.stability
    assert again.stability < good.stability
    assert again.lapses == 1


def test_fsrs_higher_retention_gives_shorter_intervals():
    hi, lo = FSRSLiteScheduler(0.95), FSRSLiteScheduler(0.8)
    a = hi.review(hi.new_state(), Rating.EASY, 0)
    b = lo.review(lo.new_state(), Rating.EASY, 0)
    assert a.due < b.due


def test_fsrs_difficulty_bounded_and_easy_lowers_it():
    sch = FSRSLiteScheduler()
    st = sch.review(sch.new_state(), Rating.GOOD, 0)
    d0 = st.difficulty
    for _ in range(10):
        st = sch.review(st, Rating.EASY, st.due)
        assert 1.0 <= st.difficulty <= 10.0
    assert st.difficulty < d0


def test_fsrs_max_interval_respected():
    sch = FSRSLiteScheduler(max_interval=30)
    st = sch.review(sch.new_state(), Rating.EASY, 0)
    for _ in range(10):
        prev = st.due
        st = sch.review(st, Rating.EASY, st.due)
        assert st.due - prev <= 30


def test_fsrs_invalid_retention():
    with pytest.raises(ValueError):
        FSRSLiteScheduler(1.0)


def test_fixed_scheduler():
    sch = FixedIntervalScheduler(3)
    st = sch.review(sch.new_state(), Rating.GOOD, 0)
    assert st.due == 3
    assert sch.review(st, Rating.AGAIN, 3).due == 4
    assert sch.name == "Fixed-3d"


def test_intervals_increase_with_consecutive_good_reviews():
    for sch in (SM2Scheduler(), FSRSLiteScheduler()):
        st, day, ivls = sch.new_state(), 0.0, []
        for _ in range(5):
            st = sch.review(st, Rating.GOOD, day)
            ivls.append(st.due - day)
            day = st.due
        assert ivls == sorted(ivls) and ivls[-1] > ivls[0], (sch.name, ivls)
