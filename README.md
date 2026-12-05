# Mandarin Corner → Anki

Turns the burned-in subtitles of Mandarin Corner (@MandarinCorner2) videos into
Anki decks, by OCR.

## Layout

    run.py           entry point: process videos, build the decks
    src/             one module per step (see Pipeline below); src/paths.py: all paths
    resources/       static inputs: video lists, HSK lists, CC-CEDICT, models, API key
    tests/           tests; tests/data/ holds their fixtures (frames, clips, cases)
    docs/design.md   the original design
    videos/mc/<id>/, videos/peppa/<id>/   per-video results (not in git):
        audio.mka, status.json, sample.jpg     downloaded
        cues.json → classified.json → cards.json
        passes/   asr, review, cleanup, audio_check, grammar, split_times
        clips/    deck clips
    out/decks/ · out/reports/ · out/logs/ · out/state/ (batch resume files)

## Run

    .venv/bin/python run.py            # process resources/videos.txt, build the deck
    .venv/bin/python run.py --build-only

Output: `out/decks/mandarin_corner.apkg` and `out/reports/report.tsv` (per video: format,
cue count, cues per minute, errors). Re-running skips videos that are done or
in no known format and retries errors. Delete `videos/mc/<id>/status.json` to redo
a video.

## Decks

A sentence's level is the HSK 3.0 level of its hardest word (names excluded; a
word in no HSK list counts as 5+).

- `Listening::HSK2 / HSK3 / HSK4 / HSK5+`: audio front; hanzi, pinyin,
  English and word breakdown on the back. Sentences with names are left out.
- `Reading::HSK4 / HSK5+`: hanzi front (names in orange); pinyin, English,
  breakdown and audio on the back.

## Pipeline

Per video (`src/process_video.py`): sample 24 frames from the stream →
pick the format → download → extract cues → keep `audio.mka` → delete the video.

- `src/formats/`: one class per on-screen subtitle layout (`region`,
  `text_map`, `read`, `detect`); `formats/__init__.py` picks one per video.
- `src/extract_cues.py`: format-agnostic segmentation (5 fps), temporal
  median per subtitle, one OCR call each, merging of repeated cues.
- `src/ocr.py`: OCR engine (RapidOCR, PP-OCRv6) and box handling.
- `src/classify.py`: HSK levels, names, generated pinyin, breakdown; drops
  low-confidence cues, cues whose hanzi disagree with the on-screen pinyin
  (`src/qa.py`), and name/interjection-only sentences.
- `src/asr.py`: transcribes each card's clip locally (SenseVoice,
  `resources/models/`) → `passes/asr.json`.
- `src/review.py`: every card goes to Claude Haiku (Message Batches,
  effort low; key in `resources/api-key.txt`) with its OCR'd lines, its
  transcript and its neighbours. Haiku returns a verdict on the text (ok, fix
  or drop), on the audio (whether the clip holds that sentence) and a
  correction of the generated pinyin if needed. Fixes are checked in code
  (`classify.apply_review`, `classify.pinyin_fix`) before use. The verdicts
  are stored in `passes/review.json`, applied by `classify.py` and
  `build_deck.py`. `review_report.py` lists every fix, drop and audio
  mismatch in `out/reports/review_report.md`; in Anki, changed notes are tagged
  `review::fixed`, `review::pinyin` or `review::no_audio`.
  Try it on a few cards first with `review.py videos/mc/<id> --sample 10`.
- `src/build_deck.py`: audio clips and the `.apkg`.

## Cleanup pass (second pass, 2026-12)

Runs on top of the first pass's results (`classified.json`, `asr.json`,
`review.json`), writing overlays only:

1. `src/cleanup.py` (Claude Haiku, Message Batches): windows of about 6
   cards. Joins cards that are parts of one sentence, cuts cards that hold two
   (never leaving a part under 4 characters), rewrites the English to cover
   exactly the card, picks the CC-CEDICT entry and glosses of each word, marks
   cards that need a grammar note, and flags cards that don't hang together.
   Code checks that the text is unchanged. → `cleanup.json`
2. `src/audio_check.py` (Gemini): flagged cards only, with their clip:
   corrected hanzi, pinyin, English and entries, applied with the first
   review's guards. → `audio_check.json`
3. `src/grammar.py` (Claude Sonnet, Message Batches): notes for the marked
   cards. → `grammar.json`
4. `src/finalize.py`: final cards → `cards.json` (each keeps its source
   start keys; cut times from the recognizer's timestamps), read by
   `build_deck.py`. Tags: `cleanup::merged / split / english / audio_fixed /
   grammar`.

Try any step on a few windows or cards first with `--sample N`; `--backend`
picks the model (`src/llm.py`: `claude:`, `claude-batch:`, `openrouter:`,
`gemini:`). Keys: `resources/api-key.txt` (Claude), `OPENROUTER_API_KEY` /
`GEMINI_API_KEY` or `~/openrouter-key.txt` / `~/gemini-key.txt`.

`review.py` is deprecated for new videos: it is to be folded into
`cleanup.py`, so a new video set gets one model pass (see the TODO there).

Data: `resources/` holds static inputs (HSK lists, CC-CEDICT, `videos.txt`);
`videos/<source>/<id>/` holds each video's results.

## Peppa Pig

    .venv/bin/python run.py --source peppa

Builds `out/decks/peppa_pig.apkg` (decks `Peppa Pig::Listening::HSK2 / HSK3-4 /
HSK5+` and `Peppa Pig::Reading::HSK4 / HSK5+`) from the videos in
`resources/peppa.txt`. These videos carry typed caption tracks, so there is no
OCR: `src/captions.py` downloads the tracks and the audio only, and lines
up hanzi (`zh-Hans`), pinyin (`zh-SG`) and English (`en-GB`) by time; some
videos hold all three in one track. Differences from Mandarin Corner:

- Character names are listed in `resources/peppa_names.tsv` (name, gloss), as
  most aren't in CC-CEDICT. Add new ones there. Sentences with names stay in
  Listening.
- The card pinyin is the subtitler's pinyin line when it fits the hanzi
  (`classify.py --caption-pinyin`); the library's only when it's missing.
- The review (`review.py --captions`) checks for typos, translates lines that
  have no English (tagged `review::translated`) and corrects the pinyin.
  Reports: `out/reports/peppa_report.tsv`, `out/reports/peppa_review_report.md`.

## Adding a format

1. Find videos in no known format: `state` = `no_format` in `out/reports/report.tsv`;
   `videos/mc/<id>/sample.jpg` shows the layout.
2. Subclass `formats.base.Format` in `src/formats/<name>.py`, add it to
   `FORMATS`.
3. Add detection fixtures (`tests/data/detect/<name>/<id>/*.jpg`) and a clip with
   expected output; check other layouts are still rejected.
4. Delete those videos' `status.json` and re-run.

## Tests

    .venv/bin/python -m pytest -n 4 tests

- `test_cases.py`: short portions of real videos around every past problem
  (`tests/data/cases.json`); one known failure is marked.
- `test_golden.py`: exact extraction of six 90 s clips; after an intended
  change, run `tests/update_golden.py` and review the diff.
- `test_detection.py`: format selection on saved frames, including layouts
  that must be rejected.
