# Unified v2 pipeline vs v1: blind comparison on a 311-cue sample

Date: 2026-12-05

## Summary

Following the pipeline unification (retiring v1 `review.py`, `classify.py`, and `cards.py`, reducing `run.py + src/` from 3,827 to ~2,950 lines) and applying all six fixes from [2026-12-05-v2-fixes-proposal.md](2026-12-05-v2-fixes-proposal.md), the unified raw-cue-to-card pipeline ran end to end on an isolated 311-cue sample (44 windows across 17 videos: 245 Mandarin Corner cues + 66 Peppa Pig cues) and was blind-judged against v1.

- **v2 won 213 of 221 pairs (96.4%). v1 won 1 (minor), and 7 were ties.**
- **Total errors dropped from 759 (v1) to 68 (v2) — 11.2× fewer errors (0.31 errors/pair vs 0.55 in the earlier bolted-on v2 run).**
- **228 of 233 final cards passed all checks (97.9%)**; 4 were dropped (1 misaligned audio clip, 1 three-cue promo window where Haiku altered text), with 0 pinyin, reading-mismatch, or `|` failures.

## What was tested

End-to-end unified pipeline directly from `cues.json` + `audio.mka` + `passes/asr.json` (no v1 `review.py` or `classified.json`):

1. **Text cleanup (`src/cleanup.py`, Claude Haiku 5.5):** 44 windows + 19 re-ask windows (`417k` in / `352k` out tokens).
2. **Audio check (`src/audio_check.py`, Gemini Flash + Haiku recheck):** 37 flagged cards (`25k` in / `5.5k` out Gemini; 21 changed cards rechecked by Haiku + 3 re-asks).
3. **Grammar notes (`src/grammar.py`, Claude Sonnet 5.5):** 55 marked cards (`61k` in / `9.3k` out tokens).
4. **Finalization (`src/finalize.py`):** 233 final cards → 228 kept (73 merged, 15 split, 19 audio-fixed, 55 grammar notes), 4 failed, 1 skipped.

## Method

- **Blind pairs (221):** each pair aligns v1 (`classified.json`) and unified v2 (`cards.json`) on the exact same stretch of source cues, labelled Deck X / Deck Y at random, with the SenseVoice transcript as a hint.
- **Three independent blind judges** (`mc_1`: 82 pairs, `mc_2`: 83 pairs, `peppa`: 56 pairs) scored every pair overall and across 5 dimensions (boundaries, hanzi, pinyin, english, words) and counted learner-facing errors.
- **One non-blind quality reviewer** evaluated all 19 audio-check edits, the 15 longest kept cards, all 55 grammar notes, and all 4 dropped cards.

## Results

### Overall (vs v1 and vs earlier bolted-on v2)

| Split | Pairs | v2 better | v1 better | Tie | Errors (v2) | Errors (v1) |
|---|---:|---:|---:|---:|---:|---:|
| Mandarin Corner (part 1) | 82 | 78 | 1 | 3 | 30 | 309 |
| Mandarin Corner (part 2) | 83 | 80 | 0 | 3 | 28 | 314 |
| Peppa Pig | 56 | 55 | 0 | 1 | 10 | 136 |
| **Total (unified v2)** | **221** | **213 (96.4%)** | **1 (0.5%)** | **7 (3.2%)** | **68 (0.31/pair)** | **759 (3.43/pair)** |
| *Earlier bolted-on v2* | *215* | *194 (90.2%)* | *1 (0.5%)* | *20 (9.3%)* | *119 (0.55/pair)* | *733 (3.41/pair)* |

Of the 214 decided pairs, 172 were major wins and 42 minor.

### By dimension (all 221 pairs)

| Dimension | v2 better | v1 better | Tie | Earlier bolted-on v2 (v2 / v1) |
|---|---:|---:|---:|---:|
| Words (segmentation & glosses) | **210** | **0** | 11 | 194 / 0 |
| Pinyin | **143** | 5 | 73 | 113 / 1 |
| English | **134** | 2 | 85 | 116 / 1 |
| Boundaries | **73** | **2** | 146 | 38 / 18 |
| Hanzi | **23** | 2 | 196 | 9 / 3 |

The single v1 win (`P036`, `mc/F0x4VrPUYK0`, minor) had both decks joining a two-speaker interruption while v2 had a malformed ellipsis and dropped `又到了` in English.

### Extras review

- **Audio-check changes (19 cards):** **12 good / 4 unsure / 3 bad.**
  - Good fixes included homophone/ASR repairs (`那儿话音 → 那个儿化音`, `太有趣的 → 太有趣了`, `好欸 → 好耶`) and false-start cleanup.
  - Bad edits (3): deleting the second `在` in `正在在工作方面` (`mc/ZJjq7UKWwZE`), stripping punctuation from pinyin on a long clause (`mc/gHgi1MLCUN4`), and deleting `去……` on a partial clip cut off after `堆肥` (`peppa/n0-7tCMSM4s`).
- **Longest 15 kept cards:** **0 / 15 joined two speakers** (7 fine, 2 borderline, 6 overly long/unsplit or channel promo boilerplate `mandarincorner.org`).
- **Grammar notes (55 notes):** **41 good / 9 ok / 5 bad.**
  - **0 / 55 mentions of "the breakdown" / "glosses" / "the card"** (completely resolved).
  - Main remaining issue: Sonnet over-applied `"是 isn't 'to be'"` (~12 cards, causing 3 of the 5 bad notes) due to the prompt example.
- **Dropped cards (4 cards):** all 4 were justified (1 genuinely misaligned clip + 3 Mandarin Corner Patreon/transcript promo fragments).

## Four polishes applied after the sample (before full run)

1. **CC-CEDICT gloss cleanup (`src/dictionary.py`):** stripped raw `CL:...`, `[pinyin]`, and `Trad|Simp` markup from glosses and resolved `erhua variant of X` (`快点儿`, `点儿`, `差一点儿`) to the base word's English glosses.
2. **URL period handling (`src/pinyin.py`):** `fullwidth()` preserves ASCII `.` when followed by an alphanumeric character (`mandarincorner.org`, decimals) while still converting sentence-ending periods.
3. **Grammar prompt (`src/grammar.py`):** instructed Sonnet to call `是` emphatic only when it truly stresses a verb/adjective rather than acting as the copula "to be".
4. **Audio-check prompt (`src/audio_check.py`):** instructed Gemini to keep pinyin punctuation matching hanzi, not delete trailing words on `partial` clips, and not mistake grammatical repeats (`正在 + 在…`) for stutters.

## Next step

Ready for the full v2 pass (reusing existing `cues.json`, `audio.mka`, and `passes/asr.json` — no re-downloads or re-OCR):

```bash
.venv/bin/python run.py --from cleanup
.venv/bin/python run.py --source peppa --from cleanup
```
