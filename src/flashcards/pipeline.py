"""End-to-end demo pipeline: notes -> cards -> exports -> simulation -> charts + metrics."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .export import write_exports
from .generator import OfflineGenerator
from .scheduling import FixedIntervalScheduler, FSRSLiteScheduler, SM2Scheduler
from .simulator import aggregate, compare, expand_difficulties


def load_notes(paths) -> dict[str, str]:
    notes = {}
    for p in sorted(Path(x) for x in paths):
        if p.suffix.lower() in {".md", ".txt"} and p.name.lower() != "readme.md":
            notes[p.stem] = p.read_text(encoding="utf-8")
    return notes


def deck_stats(cards, generator: OfflineGenerator) -> dict:
    rep = generator.last_report
    return {
        "cards_kept": len(cards),
        "cards_removed_as_duplicates": rep.n_removed if rep else 0,
        "removed_by_reason": dict(Counter(r for _, r, _ in rep.removed)) if rep else {},
        "by_type": dict(Counter(c.card_type.value for c in cards)),
        "by_difficulty": dict(Counter(c.difficulty.value for c in cards)),
        "top_key_terms": [t for t, _ in generator.keyterms.global_top_terms(10)] if generator.keyterms else [],
    }


def run_demo(data_dir="data", out_dir="outputs", n_cards=400, days=90, new_per_day=20, seeds=(0, 1, 2, 3, 4),
             make_charts=True) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    notes = load_notes(Path(data_dir).glob("*"))
    gen = OfflineGenerator()
    cards = gen.generate(notes)
    paths = write_exports(cards, out)
    (out / "deck.json").write_text(json.dumps([c.to_dict() for c in cards], indent=2), encoding="utf-8")
    stats = deck_stats(cards, gen)
    stats["notes_files"] = sorted(notes)

    diffs = expand_difficulties([c.difficulty for c in cards], n_cards, seed=42)
    schedulers = [SM2Scheduler(), FSRSLiteScheduler(0.95), FSRSLiteScheduler(0.90), FSRSLiteScheduler(0.85),
                  FSRSLiteScheduler(0.80), FixedIntervalScheduler(3)]
    results = compare(schedulers, diffs, days=days, new_per_day=new_per_day, seeds=seeds)
    sim = [aggregate(v) for v in results.values()]
    metrics = {
        "deck": stats,
        "simulation_setup": {"synthetic_cards": n_cards, "days": days, "new_cards_per_day": new_per_day,
                             "seeds": list(seeds), "difficulty_mix_from": "generated deck"},
        "simulation": sim,
        "exports": {k: str(v.name) for k, v in paths.items()},
    }
    if make_charts:
        from .charts import plot_efficiency, plot_retention_and_load
        metrics["charts"] = [
            plot_retention_and_load(results, out / "retention_and_load.png"),
            plot_efficiency(sim, out / "retention_vs_load.png"),
        ]
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
