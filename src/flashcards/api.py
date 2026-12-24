"""FastAPI interface. Run: uvicorn flashcards.api:app --app-dir src --reload"""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from .export import to_anki_basic_tsv, to_anki_cloze_tsv
from .generator import OfflineGenerator
from .models import Card, CardType, Difficulty
from .pipeline import deck_stats
from .scheduling import FSRSLiteScheduler, FSRSState, Rating, SM2Scheduler, SM2State
from .simulator import aggregate, compare, expand_difficulties

app = FastAPI(title="StudyNest Learning (fictional) - Flashcards API", version="1.0.0")


class GenerateRequest(BaseModel):
    notes: str | dict[str, str] = Field(..., description="Plain text/Markdown notes, or {name: notes}")
    deduplicate: bool = True


class CardOut(BaseModel):
    card_id: str
    card_type: str
    front: str
    back: str
    key_term: str
    topic: str
    difficulty: str
    difficulty_score: float
    tags: list[str]


class ReviewRequest(BaseModel):
    scheduler: Literal["sm2", "fsrs"] = "sm2"
    rating: int = Field(..., ge=1, le=4)
    day: float = Field(0.0, ge=0)
    state: dict | None = None
    desired_retention: float = Field(0.9, gt=0.5, lt=1.0)


class SimulateRequest(BaseModel):
    difficulty_mix: dict[Literal["easy", "medium", "hard"], int] = {"easy": 10, "medium": 10, "hard": 10}
    n_cards: int = Field(200, ge=1, le=5000)
    days: int = Field(60, ge=1, le=730)
    new_per_day: int = Field(20, ge=1, le=500)
    seeds: int = Field(3, ge=1, le=20)


class ExportRequest(BaseModel):
    cards: list[CardOut]
    note_type: Literal["basic", "cloze"] = "basic"


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/generate")
def generate(req: GenerateRequest) -> dict:
    gen = OfflineGenerator()
    cards = gen.generate(req.notes, deduplicate_cards=req.deduplicate)
    if not cards:
        raise HTTPException(status_code=422, detail="no cards could be generated from these notes")
    return {"cards": [c.to_dict() for c in cards], "stats": deck_stats(cards, gen)}


@app.post("/review")
def review(req: ReviewRequest) -> dict:
    if req.scheduler == "sm2":
        sched, cls = SM2Scheduler(), SM2State
    else:
        sched, cls = FSRSLiteScheduler(req.desired_retention), FSRSState
    try:
        state = cls(**req.state) if req.state else sched.new_state()
    except TypeError as exc:
        raise HTTPException(status_code=422, detail=f"invalid state: {exc}") from exc
    new = sched.review(state, Rating(req.rating), req.day)
    return {"scheduler": sched.name, "state": new.__dict__, "next_due_day": new.due}


@app.post("/simulate")
def simulate(req: SimulateRequest) -> dict:
    base = [Difficulty(k) for k, v in req.difficulty_mix.items() for _ in range(v)]
    if not base:
        raise HTTPException(status_code=422, detail="difficulty_mix must contain at least one card")
    diffs = expand_difficulties(base, req.n_cards, seed=42)
    res = compare([SM2Scheduler(), FSRSLiteScheduler(0.9)], diffs, req.days, req.new_per_day,
                  seeds=tuple(range(req.seeds)))
    return {"results": [aggregate(v) for v in res.values()]}


@app.post("/export", response_class=PlainTextResponse)
def export(req: ExportRequest) -> str:
    cards = [Card(CardType(c.card_type), c.front, c.back, topic=c.topic, key_term=c.key_term,
                  difficulty=Difficulty(c.difficulty), difficulty_score=c.difficulty_score, tags=c.tags)
             for c in req.cards]
    return to_anki_basic_tsv(cards) if req.note_type == "basic" else to_anki_cloze_tsv(cards)
