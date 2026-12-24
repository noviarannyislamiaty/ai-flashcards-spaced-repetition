"""Command-line interface.

Examples:
    python -m flashcards.cli generate data/*.md --out outputs
    python -m flashcards.cli review --scheduler sm2 --ratings 3 3 4 1 3
    python -m flashcards.cli simulate --cards 400 --days 90
    python -m flashcards.cli demo
"""
from __future__ import annotations

import argparse
import json
import sys

from .export import write_exports
from .generator import OfflineGenerator
from .pipeline import deck_stats, load_notes, run_demo
from .scheduling import FixedIntervalScheduler, FSRSLiteScheduler, Rating, SM2Scheduler
from .simulator import aggregate, compare, expand_difficulties


def _scheduler(name: str, retention: float):
    name = name.lower()
    if name == "sm2":
        return SM2Scheduler()
    if name == "fsrs":
        return FSRSLiteScheduler(retention)
    if name == "fixed":
        return FixedIntervalScheduler(3)
    raise SystemExit(f"unknown scheduler: {name}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="flashcards", description="StudyNest (fictional) flashcards + SRS")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate cards from notes and export them")
    g.add_argument("files", nargs="+")
    g.add_argument("--out", default="outputs")
    g.add_argument("--use-llm", action="store_true", help="use Claude if ANTHROPIC_API_KEY is set")

    r = sub.add_parser("review", help="show the schedule produced by a sequence of ratings (1-4)")
    r.add_argument("--scheduler", default="sm2", choices=["sm2", "fsrs", "fixed"])
    r.add_argument("--retention", type=float, default=0.9)
    r.add_argument("--ratings", nargs="+", type=int, required=True)

    s = sub.add_parser("simulate", help="compare schedulers on a synthetic learner")
    s.add_argument("--data", default="data")
    s.add_argument("--cards", type=int, default=400)
    s.add_argument("--days", type=int, default=90)
    s.add_argument("--new-per-day", type=int, default=20)
    s.add_argument("--seeds", type=int, default=5)

    d = sub.add_parser("demo", help="run the full demo and write outputs/")
    d.add_argument("--data", default="data")
    d.add_argument("--out", default="outputs")

    a = p.parse_args(argv)
    if a.cmd == "generate":
        notes = load_notes(a.files)
        if a.use_llm:
            from .llm import ClaudeFlashcardGenerator, llm_available
            if not llm_available():
                print("Claude adapter unavailable (no ANTHROPIC_API_KEY or anthropic package); using offline generator",
                      file=sys.stderr)
            else:
                cards = []
                llm = ClaudeFlashcardGenerator()
                for name, text in notes.items():
                    cards += llm.generate(text, topic=name)
                write_exports(cards, a.out)
                print(json.dumps({"cards_kept": len(cards), "origin": "llm"}, indent=2))
                return 0
        gen = OfflineGenerator()
        cards = gen.generate(notes)
        paths = write_exports(cards, a.out)
        print(json.dumps({**deck_stats(cards, gen), "files": {k: str(v) for k, v in paths.items()}}, indent=2))
    elif a.cmd == "review":
        sched = _scheduler(a.scheduler, a.retention)
        state, day = sched.new_state(), 0.0
        for rating in a.ratings:
            state = sched.review(state, Rating(rating), day)
            print(f"day {day:6.1f}  rating {Rating(rating).name:<5} -> next review day {state.due:6.1f} "
                  f"(interval {state.due - day:5.1f})")
            day = state.due
    elif a.cmd == "simulate":
        gen = OfflineGenerator()
        cards = gen.generate(load_notes(__import__("pathlib").Path(a.data).glob("*")))
        diffs = expand_difficulties([c.difficulty for c in cards], a.cards, seed=42)
        res = compare([SM2Scheduler(), FSRSLiteScheduler(0.9), FixedIntervalScheduler(3)], diffs, a.days,
                      a.new_per_day, seeds=tuple(range(a.seeds)))
        print(json.dumps([aggregate(v) for v in res.values()], indent=2))
    elif a.cmd == "demo":
        m = run_demo(a.data, a.out)
        print(json.dumps({"deck": m["deck"], "simulation": [
            {k: s[k] for k in ("scheduler", "avg_reviews_per_day", "mean_retention_last_30d", "final_retention")}
            for s in m["simulation"]]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
