# Mandarin Corner → Anki

Turns Mandarin Corner (@MandarinCorner2) videos (burned-in subtitles via OCR)
and Peppa Pig videos (YouTube caption tracks) into Anki decks.

## Layout

    run.py           single entry point: raw videos -> Anki .apkg + reports
    src/             pipeline modules (see Pipeline below)
    resources/       static inputs: video lists, HSK 3.0 lists, CC-CEDICT, models, API key
    tests/           unit, detection, regression, and golden OCR tests (fixtures in tests/data/)
    docs/            design notes and evaluation reports
    videos/<source>/<id>/    per-video artifacts (not in git; source = mc | peppa):
        audio.mka, status.json, sample.jpg / subs/    downloaded
        cues.json -> classified.json -> cards.json    stages
        passes/   asr, cleanup, audio_check, grammar, split_times (.json)
        clips/    deck clips (clips/check/: clips sent to audio_check)
    out/decks/ · out/reports/ · out/logs/ · out/state/ (resumable batch files)

## Run

    .venv/bin/python run.py                     # Mandarin Corner: full pipeline -> out/decks/mandarin_corner.apkg
    .venv/bin/python run.py --source peppa      # Peppa Pig: full pipeline -> out/decks/peppa_pig.apkg
    .venv/bin/python run.py --from cleanup      # skip fetch/classify/asr; run LLM passes + build
    .venv/bin/python run.py --build-only        # finalize + build .apkg + reports only
    .venv/bin/python run.py --no-llm            # fetch + classify + local ASR only

Every stage is resumable: already-downloaded videos, transcripts, and model
overlays are skipped on re-runs. Delete `videos/<source>/<id>/status.json` to
re-fetch a video.

Any LLM pass can be tested on a sample before a full run using `--sample N` or
`--keys FILE` (synchronous `claude:` is used automatically instead of batches):

    .venv/bin/python src/cleanup.py videos/mc/<id> --sample 5
    .venv/bin/python src/audio_check.py videos/mc/<id> --sample 5
    .venv/bin/python src/grammar.py videos/mc/<id> --sample 5

Keys:
- Claude: `ANTHROPIC_API_KEY` env var, else `resources/api-key.txt`
- Gemini: `GEMINI_API_KEY` env var, else `~/gemini-key.txt`

## Decks

A sentence's level is the HSK 3.0 level of its hardest non-name word (words in
no HSK list count as `HSK5+`).

- **Mandarin Corner** (`out/decks/mandarin_corner.apkg`):
  - `Listening::HSK2 / HSK3 / HSK4 / HSK5+`: audio front; hanzi, pinyin,
    English, word breakdown, and optional grammar note on the back. Sentences
    with non-HSK names are left out of Listening.
  - `Reading::HSK4 / HSK5+`: hanzi front (names in orange); audio, pinyin,
    English, breakdown, and grammar note on the back.
- **Peppa Pig** (`out/decks/peppa_pig.apkg`):
  - `Peppa Pig::Listening::HSK2 / HSK3-4 / HSK5+` and `Reading::HSK4 / HSK5+`.
  - Character names in `resources/peppa_names.tsv` stay in Listening.

Per-deck settings live in one place: `DECKS` in [src/paths.py](src/paths.py).

## Pipeline

1. **Fetch** — [src/process_video.py](src/process_video.py) (`mc`) or [src/captions.py](src/captions.py) (`peppa`):
   - `mc`: sample 24 stream frames → detect subtitle layout ([src/formats/](src/formats/)) → download → extract cues via temporal-median OCR ([src/extract_cues.py](src/extract_cues.py), [src/ocr.py](src/ocr.py)) → keep `audio.mka` → delete video.
   - `peppa`: download VTT caption tracks + `audio.mka` only and align hanzi/pinyin/English by overlap.
2. **Classify** — [src/classify.py](src/classify.py):
   - Filters `cues.json` (drops empty, low-confidence, <0.2s, hanzi/pinyin mismatches, and non-learnable cues) and attaches baseline jieba words, HSK levels, and pinyin → `classified.json`.
3. **ASR** — [src/asr.py](src/asr.py):
   - Transcribes each cue's clip locally with SenseVoice (`resources/models/`) → `passes/asr.json`.
4. **Text cleanup** — [src/cleanup.py](src/cleanup.py) (Claude Haiku 5.5, Message Batches):
   - Windows of ~6 cues with surrounding context, on-screen `ocr_pinyin`, ASR `heard`, and all CC-CEDICT entries.
   - Merges/splits into study-sized complete sentences (~40-char guide, speaker turns kept apart, never alters characters), writes card pinyin and English, picks CC-CEDICT entries and 1–2 fitting glosses (or `"NAME"`), marks cards needing grammar notes, and flags OCR/audio doubts.
   - Code checks every answer ([src/cards.py](src/cards.py)): text unchanged, no `|`, pinyin fits hanzi, words spell hanzi, valid entries & ≤3 glosses, readings match pinyin. Windows failing checks are re-asked once in a second batch. Stores raw answers → `passes/cleanup.json`.
5. **Finalize** — [src/finalize.py](src/finalize.py):
   - Deterministically folds `classified.json` + all `passes/*.json` → `cards.json` (measuring split cut times via SenseVoice timestamps in `passes/split_times.json`). Every card either checks out or gets `fail` and is excluded from the deck.
6. **Audio check** — [src/audio_check.py](src/audio_check.py) (Gemini Flash + Claude Haiku 5.5):
   - Flagged cards only: Gemini listens to the clip and returns `audio` verdict, corrected `hanzi`/`pinyin`, `fumbled`, and a concrete `reason`. Changed cards go back to Haiku (batched, persisted after each batch) for fresh English, words, and pinyin → `passes/audio_check.json`.
7. **Grammar notes** — [src/grammar.py](src/grammar.py) (Claude Sonnet 5.5, Message Batches):
   - Terse 1–3 line notes on marked cards explaining constructions not obvious from word glosses → `passes/grammar.json`.
8. **Build** — [src/build_deck.py](src/build_deck.py):
   - Slices sentence MP3s from `audio.mka` and writes `.apkg` from `cards.json`. Tags: `cleanup::merged / split / english / audio_fixed / grammar / no_audio`.

Core shared libraries: [src/paths.py](src/paths.py), [src/pinyin.py](src/pinyin.py), [src/dictionary.py](src/dictionary.py), [src/cards.py](src/cards.py), [src/llm.py](src/llm.py).

## Adding a format

1. Find `no_format` videos in `out/reports/report.tsv` and inspect `videos/mc/<id>/sample.jpg`.
2. Subclass `formats.base.Format` in `src/formats/<name>.py` and register it in `FORMATS` ([src/formats/__init__.py](src/formats/__init__.py)).
3. Add detection fixtures under `tests/data/detect/<name>/<id>/*.jpg` and a golden clip under `tests/data/clips/`.
4. Delete those videos' `status.json` and re-run `run.py`.

## Tests

    .venv/bin/python -m pytest -n 4 tests

- `test_cleanup_guards.py`: offline unit tests for pinyin, dictionary, piece mapping, cleanup validation, audio_check guards, finalize, and deck rendering.
- `test_captions.py`, `test_merge_seams.py`: VTT parsing/alignment and OCR seam merging.
- `test_cases.py`: real video regression clips (`tests/data/cases.json`; one known OCR failure marked xfail).
- `test_golden.py`: exact extraction on six 90 s clips (update via `tests/update_golden.py`).
- `test_detection.py`: format selection on saved frames.
