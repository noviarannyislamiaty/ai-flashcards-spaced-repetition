import json

from flashcards.pipeline import run_demo


def test_run_demo_small(tmp_path, root):
    m = run_demo(root / "data", tmp_path, n_cards=60, days=20, new_per_day=10, seeds=(0,), make_charts=True)
    assert m["deck"]["cards_kept"] > 0
    assert m["deck"]["cards_removed_as_duplicates"] > 0  # revision notes repeat lecture notes
    assert {s["scheduler"] for s in m["simulation"]} >= {"SM-2", "FSRS-lite@0.90", "Fixed-3d"}
    for name in ["deck.csv", "deck.json", "anki_basic.tsv", "anki_cloze.tsv", "metrics.json",
                 "retention_and_load.png", "retention_vs_load.png"]:
        assert (tmp_path / name).exists(), name
    assert (tmp_path / "retention_and_load.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert json.loads((tmp_path / "metrics.json").read_text())["simulation_setup"]["days"] == 20


def test_committed_outputs_match_readme_numbers(root):
    """The README quotes outputs/metrics.json; make sure that file exists and is coherent."""
    m = json.loads((root / "outputs" / "metrics.json").read_text())
    assert m["deck"]["cards_kept"] == sum(m["deck"]["by_type"].values())
    readme = (root / "README.md").read_text()
    assert f"{m['deck']['cards_kept']} cards" in readme
