# Mandarin Corner → Anki decks — design

## Goal
Turn Mandarin Corner (@MandarinCorner2) videos with burned-in subtitles into Anki decks:
1. **HSK2 Listening** — front: sentence audio; back: hanzi (+pinyin, English).
2. **HSK4 Reading** — front: hanzi; back: pinyin, English, word-by-word breakdown (word | pinyin | HSK | gloss), sentence audio.
3. **HSK5+ Extra** — same as HSK4 deck but for sentences above HSK4 (excluded sentences, separate deck).

Names/transliterations are allowed in the text decks, marked with color; sentences containing them are excluded from the audio (HSK2) deck.

## Key facts discovered
- Subtitles are hard-burned; OCR required (user confirmed).
- Two layouts: **A** (story videos: left word-table + bottom pinyin/English, no full hanzi line), **B** (conversation/interview videos: bottom bar with pinyin / hanzi / English lines). We target **Layout B** — most of the channel.
- RapidOCR (onnxruntime) works on Python 3.14 and reads the hanzi + English lines accurately; OCR'd pinyin loses tone marks → pinyin is generated from hanzi via pypinyin instead.

## Pipeline (per video)
1. `yt-dlp` download ≤720p video (mkv) into `videos/`.
2. **Cue extraction** (`pipeline/extract_cues.py`):
   - cv2.VideoCapture, sample ~5 fps; crop bottom 32%; threshold grayscale ≥220 → text mask.
   - Segment boundary when mask overlap with previous sample drops; OCR the middle frame of each stable segment (2x upscaled crop).
   - Row grouping by y: CJK rows → hanzi; Latin rows above hanzi → pinyin(OCR); below → English.
   - Merge adjacent segments with identical hanzi; drop empty/short ones. Output `data/cues/<id>.json` with start/end times.
3. **Classification** (`pipeline/classify.py`):
   - Resources: HSK 3.0 word lists levels 1–6 + 7–9 (drkameleon/complete-hsk-vocabulary, per user request: latest HSK, not 2012) and CC-CEDICT, in `resources/` (static data kept separate from video-derived data, per user request).
   - Video-derived data lives per video in `videos/<id>/`: `video.mkv`, `cues.json`, `classified.json`, `clips/*.mp3`.
   - Segment hanzi with jieba; per-word HSK level = lowest list containing it; unknown words: try DP decomposition into HSK subwords, else CEDICT lookup; name detection via CEDICT proper-noun gloss or capitalized mid-sentence OCR pinyin token.
   - Sentence level = max word level (names excluded from the max). Deck assignment: ≤2 and no names/unknowns → HSK2 audio deck (also appears in no other deck); ≤4 → HSK4 deck; else → HSK5+ deck. Unknown non-name words count as level 7.
   - pypinyin for sentence + per-word pinyin; CEDICT for glosses.
4. **Deck build** (`pipeline/build_deck.py`):
   - ffmpeg slices sentence mp3s from each video's audio track (cue ± 0.25s pad).
   - genanki: three decks under `Mandarin Corner::…`, note GUIDs keyed on hanzi+video for stable re-runs; dedupe identical hanzi. Output `out/mandarin_corner.apkg`.

## Starter video set
The "Chinese Listening Practice / Conversation" series (Layout B, short, slow):
sEzhUHgm6y0, KTCzAh8OiP0, Rju97nYZi1w, cwqa1P-31tY, 1jXigVspleU, m-ic7EMP_0A, UQF60F51vmk, dJ2C94C1uxg, uLGlfqZf-ws, PsfLDrvfj1I, Io9iLFWEcaE — listed in `videos.txt`; pipeline is re-runnable, add more IDs to extend.

## Error handling
- Videos whose frames yield no CJK rows (wrong layout) are flagged and skipped in the report.
- OCR confidence < 0.6 on the hanzi line → cue flagged `low_conf`, excluded from decks, kept in JSON for review.
