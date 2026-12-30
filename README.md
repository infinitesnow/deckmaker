# Deckmaker

Turns Mandarin videos, dramas, EPUB novels, and study notes into Anki flashcard
decks with HSK 3.0 leveling, CC-CEDICT word breakdowns, calibrated grammar
notes, dark-mode styling, and normal + 0.5× audio clips.

Supports four frontends built on shared dictionary, pinyin, annotation,
grading, media, and packaging modules:

1. **Video sentence decks** ([run.py](run.py)) — Mandarin Corner (`@MandarinCorner2`, burned-in subtitles via OCR) and Peppa Pig (YouTube caption tracks).
2. **Drama multi-example vocab decks** ([src/vocab_deck.py](src/vocab_deck.py)) — top-N words from a YouTube video/drama (captions or burned-in CJK OCR) with multiple real audio-clipped example sentences per word.
3. **Ebook Reading decks** ([src/ebook.py](src/ebook.py)) — Chinese `.epub` novels → both chapter-order and HSK-ordered Reading decks.
4. **Misc mixed Reading deck** ([src/misc_deck.py](src/misc_deck.py)) — cumulative Reading deck (`misc/cards.json` → `out/decks/misc.apkg`) mixing vocab, standalone sentence, and confusable-character comparison cards (also driven by the [`misc-flashcards`](.agents/skills/misc-flashcards/SKILL.md) skill).

## Layout

    run.py                     video sentence pipeline entry point (mc | peppa)
    src/                       frontends and shared libraries (see Pipelines below)
    resources/                 video lists, HSK 3.0 lists, CC-CEDICT, known_grammar.txt,
                               non_hsk_levels.json, peppa_names.tsv, SenseVoice models, API key
    videos/<source>/<id>/      per-video artifacts (not in git; source = mc | peppa | vocab):
        audio.mka, status.json, sample.jpg / subs/    downloaded
        cues.json -> cards.json                       extracted cues -> finalized cards
        passes/    asr, cleanup, decision, audio_check, grammar, split_times (.json)
                   (vocab: filter, occ_grade, pick, annotate, grammar)
        clips/     deck clips (clips/check/: clips sent to audio_check)
    books/<slug>/              per-book artifacts (chapters.json, cards.json, passes/)
    misc/cards.json            cumulative card store for the Misc deck
    .agents/skills/            agent skill for Misc flashcards
    tests/                     unit, detection, regression, and golden OCR tests
    docs/                      design notes and evaluation reports
    out/decks/ · out/reports/ · out/logs/ · out/state/ (resumable Claude batch files)

## Run

### Video sentence decks (`run.py`)

    .venv/bin/python run.py                                  # Mandarin Corner -> out/decks/mandarin_corner.apkg (+ _0.5x)
    .venv/bin/python run.py --source peppa                   # Peppa Pig -> out/decks/peppa_pig.apkg (+ _0.5x)
    .venv/bin/python run.py --from cleanup                   # skip fetch/asr; run LLM passes + build
    .venv/bin/python run.py --stages grade-grammar,grammar,build   # run specific stage(s) only
    .venv/bin/python run.py --build-only                     # finalize + build .apkg + reports only
    .venv/bin/python run.py --no-llm                         # fetch + local ASR only
    .venv/bin/python run.py --no-audio                       # skip Gemini audio_check (flagged cards stay dropped)

Valid stages for `--stages` / `--from`: `fetch`, `asr`, `cleanup`, `grade` (or
granular `grade-audio`, `grade-grammar`, `grade-junk`, `grade-hsk`), `audio`,
`grammar`, `build`. Every stage is resumable; delete `videos/<source>/<id>/status.json`
to re-fetch a video.

Individual LLM passes can be tested on a sample before a full run (`--sample N`
or `--keys FILE` switches automatically from Message Batches to synchronous `claude:`):

    .venv/bin/python src/cleanup.py videos/mc/<id> --sample 5
    .venv/bin/python src/decision_grade.py videos/mc/<id> --checks grammar,junk --dry-run
    .venv/bin/python src/audio_check.py videos/mc/<id> --sample 5
    .venv/bin/python src/grammar.py videos/mc/<id> --sample 5

### Drama vocab decks (`src/vocab_deck.py`)

    .venv/bin/python src/vocab_deck.py <youtube-url-or-id> --slug <name> --title "<Title>"
    .venv/bin/python src/vocab_deck.py <url-or-id> --ocr --top 300 --max-examples 5 --min-hsk 4
    .venv/bin/python src/vocab_deck.py <url-or-id> --dry-run          # estimate API calls/tokens
    .venv/bin/python src/vocab_deck.py <url-or-id> --build-only       # repackage .apkg from saved passes

### Ebook Reading decks (`src/ebook.py`)

    .venv/bin/python src/ebook.py path/to/book.epub --slug <name> --title "<Title>"
    .venv/bin/python src/ebook.py books/<slug> --stages grade-grammar,grammar,build
    .venv/bin/python src/ebook.py path/to/book.epub --chapters 1-5 --limit 50 --dry-run

### Misc Reading deck (`src/misc_deck.py`)

    .venv/bin/python src/misc_deck.py lookup 顺便 赚 撞 --json
    .venv/bin/python src/misc_deck.py inspect draft_sentences.json
    .venv/bin/python src/misc_deck.py add batch.json --dry-run
    .venv/bin/python src/misc_deck.py add batch.json --source 2026-12-30
    .venv/bin/python src/misc_deck.py build                           # rebuild out/decks/misc.apkg
    .venv/bin/python src/misc_deck.py list

### API keys

- Claude: `ANTHROPIC_API_KEY` env var, else `resources/api-key.txt`
- Gemini: `GEMINI_API_KEY` env var, else `~/gemini-key.txt`

## Decks

All decks use flat, tag-based layouts sorted easiest-first (rather than per-HSK
subdecks), exact official HSK 3.0 badges in word breakdown tables, dark-mode
CSS, and clickable YouTube timestamp links on video cards.

A sentence's level is the hardest non-name word's HSK 3.0 level. Words absent
from official HSK 3.0 lists use Gemini Decision 2 difficulty ratings cached in
`resources/non_hsk_levels.json` (falling back to HSK subword decomposition,
else `HSK7-9`). Cards are tagged `level::HSK2` / `HSK3` / `HSK4` / `HSK5` /
`HSK6` / `HSK7-9`.

- **Mandarin Corner** (`out/decks/mandarin_corner.apkg`, `_0.5x.apkg`):
  - `Mandarin Corner::Listening`: audio front; hanzi, pinyin, English, word breakdown, and optional grammar note on the back. Excludes sentences with non-HSK names or failed audio.
  - `Mandarin Corner::Reading`: hanzi front (names in orange); audio, pinyin, English, breakdown, and grammar note on the back.
- **Peppa Pig** (`out/decks/peppa_pig.apkg`, `_0.5x.apkg`):
  - `Peppa Pig::Listening` and `Peppa Pig::Reading`. Character names in `resources/peppa_names.tsv` stay in Listening.
- **Drama vocab** (`out/decks/<slug>.apkg`, `_0.5x.apkg`):
  - `<Title>::Reading` and `<Title>::Listening`: multi-example word cards highlighting the target word across 2–5 drama sentences, with per-example audio, collapsible word breakdowns, and optional grammar notes.
- **Ebooks** (`out/decks/<slug>_chapters.apkg` & `out/decks/<slug>_hsk.apkg`):
  - Reading-only decks: narrative chapter subdecks (`<Title>::01 ...`) and a flat HSK-ordered deck (`<Title> (HSK)`).
- **Misc** (`out/decks/misc.apkg`):
  - Single flat `Misc` Reading deck mixing `vocab` (multi-example word), `sentence` (standalone reading sentence), and `comparison` (side-by-side confusable characters/words) cards.

Per-deck video settings live in `DECKS` in [src/paths.py](src/paths.py). Audio
decks also emit a pitch-/formant-preserved 0.5× speed copy (`<deck>_0.5x.apkg`,
via `rubberband`; skip with `--no-slow`).

## Pipelines

### Video sentence pipeline (`run.py`)

1. **Fetch** — [src/process_video.py](src/process_video.py) (`mc`) or [src/captions.py](src/captions.py) (`peppa`):
   - `mc`: sample 24 stream frames → detect layout ([src/formats/](src/formats/)) → download → temporal-median OCR ([src/extract_cues.py](src/extract_cues.py), [src/ocr.py](src/ocr.py)) → keep `audio.mka` → delete video.
   - `peppa`: download VTT caption tracks + `audio.mka` and align hanzi/pinyin/English by overlap.
2. **ASR** — [src/asr.py](src/asr.py):
   - Transcribes each usable cue's clip locally with SenseVoice (`resources/models/`) → `passes/asr.json`.
3. **Text cleanup** — [src/cleanup.py](src/cleanup.py) (Claude Haiku 5.5, Message Batches):
   - Filters `cues.json` ([src/dictionary.py](src/dictionary.py)), groups into ~6-cue windows with context, `ocr_pinyin`, ASR `heard`, and CC-CEDICT entries.
   - Merges/splits into study-sized complete sentences (~40-char guide, speaker turns kept apart, never alters characters), writes pinyin and English, picks CC-CEDICT entries and 1–2 fitting glosses (or `"NAME"`), and saves raw answers → `passes/cleanup.json`.
   - Validates every answer (`pick_problems` in [src/finalize.py](src/finalize.py)) and re-asks failing windows once.
4. **Decision grading** — [src/decision_grade.py](src/decision_grade.py) (Gemini Decision 2, 0 output tokens):
   - Scores cards for `needs_audio_check`, `needs_grammar` (against `resources/known_grammar.txt`), and `is_junk` → `passes/decision.json`, and rates unseen non-HSK words → `resources/non_hsk_levels.json`.
5. **Finalize** — [src/finalize.py](src/finalize.py):
   - Deterministically folds `cues.json` + all `passes/*.json` → `cards.json` (measuring split cut times via SenseVoice timestamps in `passes/split_times.json`). Every card either checks out or gets `fail` and is excluded.
6. **Audio check** — [src/audio_check.py](src/audio_check.py) (Gemini Flash + Claude Haiku 5.5):
   - Flagged cards only: Gemini listens to the clip and returns `audio` verdict, corrected `hanzi`/`pinyin`, `fumbled`, and `reason`. Changed cards go back to Haiku for fresh English, words, and pinyin → `passes/audio_check.json`.
7. **Grammar notes** — [src/grammar.py](src/grammar.py) (Claude Sonnet 5.5, Message Batches):
   - Terse 0–3 line structural notes on marked cards, skipping patterns already in `resources/known_grammar.txt` → `passes/grammar.json`.
8. **Build** — [src/build_deck.py](src/build_deck.py):
   - Slices sentence MP3s from `audio.mka` and writes 1× and 0.5× `.apkg` decks. Tags: `level::HSK*`, `cleanup::merged / split / english / audio_fixed / grammar / no_audio`, `speed::0.5x`.

### Other frontends

- **Drama vocab** ([src/vocab_deck.py](src/vocab_deck.py)): fetches VTT captions or runs burned-in CJK OCR ([src/formats/hardsub_cjk.py](src/formats/hardsub_cjk.py)) + SenseVoice ASR → filters top-N candidate words and prefilters occurrences via Gemini Decision 2 → stitches clean example sentences with Haiku → annotates sentences ([src/annotate.py](src/annotate.py)) → Sonnet grammar notes → builds 1× and 0.5× word `.apkg` decks.
- **Ebooks** ([src/ebook.py](src/ebook.py)): parses `.epub` chapters into study-sized sentences → prefetches jieba pinyin and annotates windows with Haiku ([src/annotate.py](src/annotate.py)) → Gemini Decision 2 grammar/junk grading → Sonnet grammar notes → builds `<slug>_chapters.apkg` and `<slug>_hsk.apkg`.
- **Misc** ([src/misc_deck.py](src/misc_deck.py)): validates agent- or user-authored `vocab`, `sentence`, and `comparison` JSON entries against CC-CEDICT, HSK 3.0, and pinyin alignment rules, merges into `misc/cards.json`, and builds `out/decks/misc.apkg`.

Core shared libraries: [src/paths.py](src/paths.py), [src/pinyin.py](src/pinyin.py), [src/dictionary.py](src/dictionary.py), [src/llm.py](src/llm.py), [src/media.py](src/media.py), [src/annotate.py](src/annotate.py), [src/decks.py](src/decks.py).

## Tests

    .venv/bin/python -m pytest -n 4 tests

Binary test media (video clips and sample frames listed in `tests/data/sources.json`)
are excluded from git. On a fresh clone, run once to enable the OCR and
format-detection suites:

    .venv/bin/python tests/fetch_data.py
