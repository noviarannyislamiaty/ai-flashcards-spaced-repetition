# AI Flashcard Generator + Spaced Repetition Scheduler

Portfolio project for **StudyNest Learning (fictional)**, an online tutoring startup. The company and its
brief are invented for this demo; no real client, brand or student data is involved.

## Client problem

StudyNest tutors were writing flashcards by hand after every lesson. Students also paste in the same notes
more than once (lecture notes plus their own revision notes), so decks filled up with repeats. The startup
wanted:

1. paste study notes (plain text or Markdown) and get good flashcards back: Q/A, cloze deletions and
   concept-definition cards;
2. no duplicates, and a difficulty tag on every card;
3. a review schedule (SM-2, plus a modern FSRS-style option);
4. a way to show tutors and parents the trade-off between **retention** and **daily study load**;
5. export to an **Anki-compatible** TSV/CSV file, so students can keep using the app they already have;
6. everything testable offline, with an optional LLM path that cannot break the app when it returns bad
   output.

## Solution

| Piece | What it does | Module |
|---|---|---|
| Note parser | Markdown cleanup, headings become topics, bullets, sentence splitting that handles abbreviations (e.g., i.e.) and decimals | `text.py` |
| Key-term model | TF-IDF (unigrams + bigrams, one sentence = one document) for key terms and term rarity, with a small verb/adverb filter so verbs are never chosen as cloze answers | `keyterms.py` |
| Offline generator | Definition patterns (`X is/are/means/refers to ...`, `... is called X`) produce a Q/A card and a reverse concept card (the term is masked in the prompt). Every sentence of 7+ words gets one cloze; defined terms from the whole glossary are preferred, then TF-IDF terms | `generator.py` |
| Dedup | Exact match after normalisation, then near-duplicates by token Jaccard (default threshold 0.8, same card type only) | `dedup.py` |
| Difficulty | Deterministic 0-1 score (answer length, context length, IDF rarity, numbers), bucketed easy / medium / hard | `difficulty.py` |
| Schedulers | **SM-2** (classic SuperMemo-2), **FSRS-lite** (FSRS-4.5 formulas with fixed default weights and a configurable target retention), fixed-interval baseline | `scheduling/` |
| Review simulator | Synthetic learners with a hidden memory model; compares schedulers on retention vs. reviews per day over several seeds | `simulator.py` |
| Export | Anki import files with header lines (`#separator:tab`, `#html:false`, `#tags column:3`): Basic note type and Cloze note type, plus a full CSV and JSON | `export.py` |
| Optional Claude adapter | Used only when `ANTHROPIC_API_KEY` is set and the `anthropic` package is installed. It requests JSON through structured outputs, then validates every card with Pydantic (types, enums, lengths, cloze shape, no extra keys). Invalid output is retried, then rejected | `llm.py` |
| Interfaces | CLI (`generate`, `review`, `simulate`, `demo`) and a FastAPI app (`/generate`, `/review`, `/simulate`, `/export`, `/health`) | `cli.py`, `api.py` |

### Architecture

```
notes (.md/.txt) ──► text.segment_notes ──► sentences + topics
                                   │
                     keyterms.KeyTermModel (TF-IDF)
                                   │
        generator.OfflineGenerator ─┼─► Q/A + concept cards (definition patterns)
        (or llm.ClaudeFlashcardGenerator, optional, schema-validated)
                                   └─► cloze cards (glossary term > TF-IDF term)
                                   │
                difficulty.tag_difficulty ──► dedup.deduplicate
                                   │
          ┌────────────────────────┼─────────────────────────┐
     export.py                scheduling/               simulator.py ──► charts.py
 (Anki TSV, CSV, JSON)   (SM-2, FSRS-lite, fixed)   (retention vs load)    (PNG)
                                   │
                         cli.py  /  api.py (FastAPI)
```

## How to run

```bash
python3 -m pip install -r requirements.txt     # numpy, pandas, scikit-learn, matplotlib, pydantic, fastapi, httpx, pytest
python3 run_demo.py                            # full offline demo, writes outputs/
python3 -m pytest -q                           # test suite

# CLI
PYTHONPATH=src python3 -m flashcards.cli generate data/*.md --out outputs
PYTHONPATH=src python3 -m flashcards.cli review --scheduler fsrs --ratings 3 3 3 1 3 3
PYTHONPATH=src python3 -m flashcards.cli simulate --cards 400 --days 90

# API (needs uvicorn: python3 -m pip install uvicorn)
uvicorn flashcards.api:app --app-dir src --reload
curl -X POST localhost:8000/generate -H 'content-type: application/json' \
     -d '{"notes": "Evaporation is the change of liquid water into water vapour."}'

# Optional: LLM generation with Claude
python3 -m pip install anthropic
ant auth login            # or: export ANTHROPIC_API_KEY=...
PYTHONPATH=src python3 -m flashcards.cli generate data/*.md --use-llm
```

To import into Anki: File > Import > `outputs/anki_basic.tsv` (Basic note type) and
`outputs/anki_cloze.tsv` (Cloze note type). Tags such as `difficulty::hard` and `type::qa` come along.

## Measured demo results

All numbers below come from `python3 run_demo.py` (see `outputs/metrics.json` and
`outputs/demo_console.txt`). The input is four short, original notes files in `data/`: photosynthesis,
fractions basics, the water cycle, and a student's photosynthesis revision notes that repeat some lines on
purpose.

**Deck generation (offline, deterministic):**

- **74 cards** kept: 21 Q/A, 21 concept, 32 cloze
- **12 duplicates removed**: 10 exact, 2 near-duplicates (for example "tiny pores on the leaf surface" vs.
  "small pores on the surface of a leaf")
- Difficulty mix: 23 easy, 27 medium, 24 hard
- Top TF-IDF terms: water, fraction, denominator, oxygen, carbon, carbon dioxide, dioxide, light, numerator,
  number

**Scheduler simulation:** 400 synthetic cards that keep the generated deck's difficulty mix, 90 days, 20 new
cards a day, mean of 5 seeds (the std over seeds is in `metrics.json`).

| Scheduler | Total reviews | Avg reviews/day | Peak/day | Mean retention, last 30 days | Retention on day 90 | Reviews per card |
|---|---:|---:|---:|---:|---:|---:|
| SM-2 | 3770.0 | 41.89 | 101.6 | 94.90% | 94.66% | 9.43 |
| FSRS-lite, target 0.95 | 4098.4 | 45.54 | 137.8 | 95.16% | 95.35% | 10.25 |
| FSRS-lite, target 0.90 | 3385.4 | 37.62 | 106.0 | 92.59% | 94.73% | 8.47 |
| FSRS-lite, target 0.85 | 3047.4 | 33.86 | 93.4 | 90.20% | 92.23% | 7.62 |
| FSRS-lite, target 0.80 | 2970.2 | 33.00 | 87.0 | 88.23% | 90.77% | 7.43 |
| Fixed 3-day baseline | 11287.4 | 125.41 | 160.0 | 99.77% | 99.86% | 28.22 |

What the numbers say:

- The FSRS-lite target retention works as a dial. Going from 0.95 to 0.80 cuts total reviews by 27.5%
  (4098 to 2970) and lowers 30-day retention by about 7 points.
- FSRS-lite at 0.90 needs 10.2% fewer reviews than SM-2, but its 30-day retention is also 2.3 points lower.
  **In this toy learner model SM-2 sits slightly above the FSRS-lite curve**, so the demo does *not* show
  FSRS-lite beating SM-2. It shows that FSRS-lite lets you pick your own point on the curve.
- Reviewing every 3 days keeps retention near 100% but costs 3.0x the reviews of SM-2. That is the
  "cramming" cost the startup wanted to show parents.

Charts: `outputs/retention_and_load.png` (retention and 7-day review load per day) and
`outputs/retention_vs_load.png` (retention vs. study load).

![Retention and load](outputs/retention_and_load.png)
![Retention vs load](outputs/retention_vs_load.png)

Example review traces (`outputs/review_trace_*.txt`), ratings Good, Good, Good, Again, Good, Good:
SM-2 intervals are 1, 6, 15, 1, 1, 6 days; FSRS-lite at 0.90 gives 4, 15, 49, 6, 17, 44 days.

## What is tested / not tested

**Tested** (111 pytest tests, all passing, no network):

- sentence splitting, Markdown cleanup, heading-to-topic tracking, bullets
- definition detection, including negative cases (pronoun subjects, "is in ...", too-short definitions)
- cloze construction: whole-word match, case kept, exactly one deletion, answer equals hidden text, no verb
  answers on the sample deck
- concept cards mask the term; plural questions; tags; deterministic output
- exact and near-duplicate removal, threshold behaviour, types kept apart
- difficulty bucket boundaries and that the score rises with rarity and length
- SM-2 against the published formula (intervals 1, 6, then I x EF; EF updates; EF floor 1.3; lapses)
- FSRS-lite: forgetting curve (R = 0.9 at t = S), interval inversion, stability up on success and down on
  failure, difficulty bounds, target retention vs. interval, max-interval cap
- simulator: reproducible with a seed, bookkeeping, fixed daily review costs more than adaptive schedulers,
  higher FSRS target means more load and more retention
- Anki TSV headers, tab sanitising, CSV round trip, export files written
- Claude adapter **with a mock client only**: request shape (model, JSON schema, fallbacks), retry after
  invalid JSON, giving up, refusal and truncation handling, 8 kinds of schema violations, de-duplication
  of LLM cards, behaviour with no API key
- FastAPI endpoints through `TestClient`, CLI commands, the full demo pipeline

**Not tested / limitations:**

- **No real Claude API call was made.** The live adapter is only exercised against a mock; real output
  quality, latency and cost are unmeasured.
- Card quality was checked by reading the 74 demo cards, not by students or teachers. The rule-based
  generator only understands simple definition sentences; complex prose gives mostly cloze cards.
- The simulator's learner model is a toy chosen for this demo, not fitted to real review logs.
  Scheduler rankings could change with real data.
- FSRS-lite uses FSRS-4.5-style formulas with fixed default weights; it is not the official FSRS
  implementation and does no per-user weight optimisation.
- The Anki files follow Anki's documented import header format but were not imported into a running Anki
  install here.
- The FastAPI app was tested in-process; it was not load-tested or deployed.
