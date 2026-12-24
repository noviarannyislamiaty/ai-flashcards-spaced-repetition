import json

import pytest
from fastapi.testclient import TestClient

from flashcards.api import app
from flashcards.cli import main

client = TestClient(app)
NOTES = "# Water\nEvaporation is the change of liquid water into water vapour.\n" \
        "Runoff is water that flows over the land surface into streams."


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_generate_endpoint():
    r = client.post("/generate", json={"notes": NOTES})
    assert r.status_code == 200
    body = r.json()
    assert body["stats"]["cards_kept"] == len(body["cards"]) == 6
    assert {c["card_type"] for c in body["cards"]} == {"qa", "cloze", "concept"}


def test_generate_empty_notes_422():
    assert client.post("/generate", json={"notes": "  "}).status_code == 422


def test_review_endpoint_sm2_chain():
    r1 = client.post("/review", json={"scheduler": "sm2", "rating": 3, "day": 0}).json()
    r2 = client.post("/review", json={"scheduler": "sm2", "rating": 3, "day": 1, "state": r1["state"]}).json()
    assert r1["next_due_day"] == 1 and r2["next_due_day"] == 7


def test_review_endpoint_fsrs_and_validation():
    r = client.post("/review", json={"scheduler": "fsrs", "rating": 4, "day": 0})
    assert r.status_code == 200 and r.json()["scheduler"] == "FSRS-lite@0.90"
    assert client.post("/review", json={"rating": 7}).status_code == 422
    assert client.post("/review", json={"rating": 3, "state": {"bogus": 1}}).status_code == 422


def test_simulate_endpoint():
    r = client.post("/simulate", json={"n_cards": 40, "days": 20, "new_per_day": 10, "seeds": 1})
    names = [x["scheduler"] for x in r.json()["results"]]
    assert names == ["SM-2", "FSRS-lite@0.90"]


def test_export_endpoint():
    cards = client.post("/generate", json={"notes": NOTES}).json()["cards"]
    tsv = client.post("/export", json={"cards": cards, "note_type": "cloze"}).text
    assert tsv.startswith("#separator:tab") and "{{c1::" in tsv


def test_cli_review(capsys):
    assert main(["review", "--scheduler", "sm2", "--ratings", "3", "3", "3"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 3 and "interval   6.0" in out[1]


def test_cli_generate(tmp_path, root, capsys):
    files = [str(p) for p in (root / "data").glob("*.md")]
    assert main(["generate", *files, "--out", str(tmp_path)]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["cards_kept"] > 0 and (tmp_path / "anki_basic.tsv").exists()


def test_cli_generate_use_llm_falls_back_offline(tmp_path, root, capsys, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    files = [str(root / "data" / "water_cycle.md")]
    assert main(["generate", *files, "--out", str(tmp_path), "--use-llm"]) == 0
    captured = capsys.readouterr()
    assert "offline" in captured.err and json.loads(captured.out)["cards_kept"] > 0


def test_cli_unknown_command():
    with pytest.raises(SystemExit):
        main(["fly"])
