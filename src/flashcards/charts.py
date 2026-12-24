"""Matplotlib charts of simulator output."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"SM-2": "#2a6fdb", "FSRS-lite@0.90": "#e07b39", "Fixed-3d": "#7a7a7a"}
FALLBACK = ["#3a9d5d", "#9b59b6", "#c0392b", "#16a085"]


def _color(name: str, i: int) -> str:
    return COLORS.get(name, FALLBACK[i % len(FALLBACK)])


def plot_retention_and_load(results: dict, path, show=("SM-2", "FSRS-lite@0.90", "Fixed-3d")) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for i, name in enumerate(n for n in show if n in results):
        runs = results[name]
        ret = np.mean([r.retention_per_day for r in runs], axis=0)
        load = np.mean([r.reviews_per_day for r in runs], axis=0)
        smooth = np.convolve(load, np.ones(7) / 7, mode="valid")
        days = np.arange(1, len(ret) + 1)
        ax1.plot(days, ret * 100, label=name, color=_color(name, i), lw=2)
        ax2.plot(np.arange(7, len(load) + 1), smooth, label=name, color=_color(name, i), lw=2)
    ax1.set(title="Estimated retention of studied cards", xlabel="Day", ylabel="Mean recall probability (%)")
    ax2.set(title="Daily review load (7-day average)", xlabel="Day", ylabel="Reviews per day")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.suptitle("Simulated learner, 400 cards, 20 new/day, mean of 5 seeds", fontsize=10, color="#444")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return str(Path(path).name)


def plot_efficiency(summaries: list[dict], path) -> str:
    fig, ax = plt.subplots(figsize=(7, 4.8), constrained_layout=True)
    fsrs = sorted([s for s in summaries if s["scheduler"].startswith("FSRS")], key=lambda s: s["avg_reviews_per_day"])
    if fsrs:
        ax.plot([s["avg_reviews_per_day"] for s in fsrs], [s["mean_retention_last_30d"] * 100 for s in fsrs],
                "-o", color="#e07b39", label="FSRS-lite (target 0.80-0.95)")
        for s in fsrs:
            ax.annotate(s["scheduler"].split("@")[1], (s["avg_reviews_per_day"], s["mean_retention_last_30d"] * 100),
                        textcoords="offset points", xytext=(6, -10), fontsize=8, color="#e07b39")
    for i, s in enumerate(x for x in summaries if not x["scheduler"].startswith("FSRS")):
        ax.scatter(s["avg_reviews_per_day"], s["mean_retention_last_30d"] * 100, s=70,
                   color=_color(s["scheduler"], i), label=s["scheduler"], zorder=3)
    ax.set(title="Retention vs. study load", xlabel="Average reviews per day",
           ylabel="Mean retention, last 30 days (%)")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return str(Path(path).name)
