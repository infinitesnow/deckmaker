#!/usr/bin/env python3
"""YouTube video/drama -> Top-N multi-example vocabulary flashcards (.apkg).

Designed for videos whose subtitles have typos or fragmented cues (e.g. short
dramas): extracts the most frequent real vocabulary words, uses local SenseVoice
ASR + Gemini 3.8 Flash to curate words and select/stitch multiple clean real
sentences per word (fixing obvious subtitle typos against the audio), annotates
unique sentences in compact 6-sentence batches with Claude Haiku 5.5, optionally
adds Claude Sonnet 5.5 grammar notes, slices audio clips, and builds normal
(1.0x) and slow (0.5x) Anki decks ordered by word frequency.

Each Anki card focuses on ONE target word with multiple drama example sentences
shown on the front, and the word's reading/gloss plus audio, pinyin, English,
grammar notes, and collapsible word breakdowns for every example on the back.

Data layout:
  videos/vocab/<id>/
      status.json                 video metadata & fetch stats
      subs/<id>.*.vtt             downloaded caption tracks (if available)
      audio.mka                   continuous audio track for clip slicing
      cues.json                   timed raw subtitle cues
      passes/asr.json             SenseVoice ASR transcripts per cue
      passes/word_filter.json     Pass 1: keep / name / skip curation
      passes/pick.json            Pass 2: multi-sentence selection & stitching
      passes/annotate.json        Pass 3: pinyin, English, CC-CEDICT, grammar flags
      passes/grammar.json         Pass 4: Sonnet grammar notes
      clips/                      sliced MP3 clips (1.0x and 0.5x)
      cards.json                  finalized multi-example word cards
  out/decks/<slug>.apkg           Reading + Listening (1.0x)
  out/decks/<slug>_0.5x.apkg      Reading + Listening (0.5x)
  out/reports/<slug>_summary.md   run summary

usage:
  vocab_deck.py URL_OR_ID [--slug NAME] [--title TITLE] [--top 300]
                [--max-examples 5] [--min-count 2] [--min-hsk 0] [--ocr]
                [--stop-after filter|pick|annotate] [--sync] [--limit N]
                [--no-asr] [--no-grammar] [--no-slow] [--build-only] [--dry-run]
"""
import argparse
import difflib
import hashlib
import html
import json
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import genanki

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402
from asr import load_audio, make_recognizer  # noqa: E402
from build_deck import (  # noqa: E402
    CSS,
    PAD_AFTER,
    PAD_BEFORE,
    mark_names,
    slice_audio,
)
from captions import parse_vtt  # noqa: E402
from dictionary import Dictionary, UNKNOWN, level_name, sentence_level  # noqa: E402
from ebook import (  # noqa: E402
    SCHEMA as ANNOTATE_SCHEMA,
    _norm_words,
    _resolve_pinyin,
    _split_glued,
    normalize_text,
    prefetch_pinyin,
    reask_prompt as reask_annotate_prompt,
    window_problems as annotate_window_problems,
)
from finalize import _check_words, cjk  # noqa: E402
from grammar import SCHEMA as GRAMMAR_SCHEMA, SYSTEM as GRAMMAR_SYSTEM, prompt as grammar_prompt  # noqa: E402
from paths import (  # noqa: E402
    CJK_RE,
    DECKS_DIR,
    REPORTS,
    VIDEOS,
    YTDLP,
    cue_key,
    load_json,
    pass_path,
    state_path,
    write_json,
)
from pinyin import pinyin_fits, reading_mismatches  # noqa: E402

VOCAB_VIDEOS_DIR = VIDEOS / "vocab"
DECISION_MODEL = "gemini-decision-2"
GEMINI_BACKEND = "gemini:gemini-3.8-flash"
HAIKU_BACKEND = "claude-batch:claude-haiku-5-5"
SONNET_BACKEND = "claude-batch:claude-sonnet-5-5"
FILTER_VERSION = 2
OCC_GRADE_VERSION = 1
PICK_VERSION = 3
ANNOTATE_VERSION = 1

ZH_LANGS = ("zh-Hans", "zh-CN", "zh")
DEFAULT_MAX_EXAMPLES = 5
DEFAULT_MIN_EXAMPLES = 2
MIN_OCC_SPACING = 5.0
OCC_POOL_EXTRA = 2
OCC_THRESH = 0.55
WINDOW_RADIUS = 3
MAX_CUE_GAP = 2.5
MAX_CARD_CUES = 6
MAX_CARD_SECONDS = 18.0
MIN_CARD_CJK = 4
MIN_FIDELITY = 0.55
DECISION_FILTER_CHUNK = 900
DECISION_OCC_CHUNK = 400
ANNOTATE_WINDOW = 6

VOCAB_CSS = CSS + """
.target-word { font-size: 46px; font-weight: bold; margin-bottom: 10px; color: #1a1a1a; }
.target-meta { font-size: 19px; color: #3a6ea5; margin-bottom: 10px; }
.target-meta .gloss { color: #333; }
.target-meta .lv { color: #888; font-size: 15px; margin-left: 6px; }
.hl { background: #fff0a8; color: #1a1a1a; border-radius: 3px; padding: 0 2px; }
.examples-front { text-align: left; max-width: 28em; margin: 10px auto 0; }
.ex-front { font-size: 28px; line-height: 1.5; padding: 7px 0; border-bottom: 1px solid #eee; }
.ex-front:last-child { border-bottom: none; }
.examples-back { text-align: left; max-width: 36em; margin: 12px auto 0; }
.ex-block { padding: 10px 0; border-bottom: 1px solid #ddd; }
.ex-block:last-child { border-bottom: none; }
.ex-hanzi { font-size: 26px; line-height: 1.4; }
.ex-pinyin { color: #3a6ea5; font-size: 17px; margin-top: 3px; }
.ex-english { color: #333; font-size: 17px; margin-top: 3px; }
.ex-audio { margin-right: 6px; }
details.bd { margin-top: 6px; font-size: 15px; color: #666; }
details.bd summary { cursor: pointer; }
table.breakdown { margin: 6px 0 0; font-size: 15px; }
table.breakdown tr.target { background: #fff4cc; color: #1a1a1a; font-weight: bold; }
.listen-count { font-size: 16px; color: #777; margin-top: 6px; }

.nightMode .target-word { color: #f5f5f5; }
.nightMode .target-meta { color: #7eb6ff; }
.nightMode .target-meta .gloss { color: #dcdcdc; }
.nightMode .target-meta .lv { color: #a0a0a0; }
.nightMode .hl { background: #5a4400; color: #fff0a8; }
.nightMode .ex-front { border-bottom-color: #3a3a3a; }
.nightMode .ex-block { border-bottom-color: #3a3a3a; }
.nightMode .ex-pinyin { color: #7eb6ff; }
.nightMode .ex-english { color: #dcdcdc; }
.nightMode details.bd { color: #aaa; }
.nightMode table.breakdown tr.target { background: #4a3800; color: #fff0a8; }
.nightMode .listen-count { color: #aaa; }
"""

VOCAB_FIELDS = [
    {"name": n} for n in ("Word", "WordMeta", "ExamplesFront", "ExamplesBack", "Audio", "Source")
]

VOCAB_READ_MODEL = genanki.Model(
    1607392431, "Drama Vocab Reading (Multi-Example)", fields=VOCAB_FIELDS, css=VOCAB_CSS,
    templates=[{
        "name": "Reading",
        "qfmt": "<div class='target-word'>{{Word}}</div><div class='examples-front'>{{ExamplesFront}}</div>",
        "afmt": ("<div class='target-word'>{{Word}}</div>"
                 "<div class='target-meta'>{{WordMeta}}</div>"
                 "<hr id=answer>"
                 "<div class='examples-back'>{{ExamplesBack}}</div>"
                 "<div class='source'>{{Source}}</div>"),
    }],
)

VOCAB_LISTEN_MODEL = genanki.Model(
    1607392432, "Drama Vocab Listening (Multi-Example)", fields=VOCAB_FIELDS, css=VOCAB_CSS,
    templates=[{
        "name": "Listening",
        "qfmt": "{{Audio}}<div style='font-size:50px'>&#128266;</div><div class='listen-count'>{{Source}}</div>",
        "afmt": ("<div class='target-word'>{{Word}}</div>"
                 "<div class='target-meta'>{{WordMeta}}</div>"
                 "<hr id=answer>"
                 "<div class='examples-back'>{{ExamplesBack}}</div>"
                 "<div class='source'>{{Source}}</div>"),
    }],
)

# ---------------------------------------------------------------- LLM prompts & schemas
FILTER_SYSTEM = """You curate a vocabulary study list extracted from a Mandarin drama's subtitles.

You receive numbered candidate multi-character Chinese tokens with their frequency in the drama and sample subtitle lines. Classify each token into one of three categories:
- "keep": a genuine, learnable Mandarin vocabulary word or useful compound/term (nouns, verbs, adjectives, adverbs, idioms, workplace/domain compounds like 翻译, 公司, 合同, 行政部, 推荐信, 供应商, 同传, 专业, 负责, 合作). Keep useful words regardless of HSK level.
- "name": a person/character name, surname+title (e.g. 沈念, 赵彦明, 方晴, 马丁, 陆总, 沈姐, 赵主管), company/brand name (e.g. 言桥, 华盛), or specific place name (e.g. 景州). (Do NOT mark ordinary language/country words like 法语, 英语, 法国, 中国 as "name" — mark those "keep".)
- "skip": NOT worth a dedicated vocabulary card:
  1. Glued non-word fragments or number/demonstrative+measure combinations (e.g. 一个, 这个, 那个, 六年, 一件, 这件, 这次, 这是, 那是, 一次, 年前, 不算, 做完, 发来, 给了).
  2. Subtitle typos or OCR garbage.
  3. Ultra-basic closed-class pronouns, conjunctions, or filler/structural words (e.g. 我们, 你们, 他们, 她们, 什么, 没有, 不是, 自己, 就是, 怎么, 所以, 如果, 一下, 不会, 这样, 那样, 那边, 这边, 不用, 已经, 因为, 但是, 然后, 可以, 为什么, 还有, 知道, 觉得, 谢谢).

Return one classification entry per numbered input word, in order."""

FILTER_SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "w": {"type": "string"},
            "kind": {"type": "string", "enum": ["keep", "name", "skip"]},
        },
        "required": ["w", "kind"],
        "additionalProperties": False,
    }}},
    "required": ["items"],
    "additionalProperties": False,
}

PICK_SYSTEM = """You extract ALL clean, natural Mandarin example sentences from a Chinese drama for ONE target vocabulary word.

You receive:
- The target word `w` and its frequency in the drama.
- Up to K candidate occurrences (`Occurrence 1` .. `Occurrence K`). Each occurrence shows a local window of consecutive numbered subtitle cues `[0]`, `[1]`, ... with timestamps, raw subtitle hanzi, and `heard` (what a local speech recognizer heard). Raw subtitles lack punctuation, often split one sentence across 2-3 short cues, and sometimes contain homophone typos or OCR glitches (e.g. 事物 for 事务, 他们 for 它们, 结東 for 结束).

Your job:
Evaluate EVERY candidate occurrence and return one entry in `examples` for EACH occurrence that gives a clear, natural, complete sentence using the target word (skip any occurrence that is garbled, incomplete, nonsensical, or duplicates another chosen example). Return `examples: []` ONLY if no candidate is usable.

For each kept example:
1. `occ`: which candidate occurrence (1..K), at most one example per occurrence.
2. `start_cue`, `end_cue`: contiguous inclusive cue indices (1 to 6 cues, <=18s) forming ONE complete, natural, study-sized sentence (~6-40 Chinese characters) containing the target word. Do NOT merge two different speakers' turns.
3. `hanzi`: the exact spoken Chinese sentence for `[start_cue, end_cue]`. Add natural Chinese punctuation (`，。？！`) and fix obvious subtitle typos/homophones using `heard` as evidence (e.g. 事物->事务, 结東->结束). If a sentence or word begins in an earlier cue or finishes in a later cue, include that cue in `[start_cue, end_cue]` so the sliced audio clip holds the full sentence — NEVER borrow words from outside `[start_cue, end_cue]` or invent text. The target word MUST appear in `hanzi`.
4. `reason`: briefly note any typo fixed (e.g. `"fixed 事物->事务"`), else `""`."""

PICK_SCHEMA = {
    "type": "object",
    "properties": {
        "examples": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "occ": {"type": "integer"},
                "start_cue": {"type": "integer"},
                "end_cue": {"type": "integer"},
                "hanzi": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["occ", "start_cue", "end_cue", "hanzi", "reason"],
            "additionalProperties": False,
        }},
    },
    "required": ["examples"],
    "additionalProperties": False,
}

ANNOTATE_SYSTEM = """You annotate Mandarin sentences from a Chinese drama for an English-speaking learner's flashcards.

You receive numbered sentences (#1..#N), each with prefetched `pinyin` and CC-CEDICT dictionary entries. Return EXACTLY one entry per numbered sentence, in order (matching `i`), keeping each sentence's hanzi unchanged.

For each sentence:
- i: the sentence's number (1..N).
- fixed_pinyin: "" when the given prefetched `pinyin` is already accurate. Otherwise write the full corrected pinyin line — fix wrong polyphone readings (地 dì->de, 得 dé->de, 长 cháng->zhǎng, 还 hái->huán, 行 xíng->háng, 着 zhe->zháo, 了 le->liǎo), spoken numbers (2,000 -> liǎngqiān, 6年 -> liù nián), wrong neutral tones, proper-name capitalization, or broken word splits; do NOT rewrite for trivial spacing. Must match every character of hanzi and agree with your chosen dictionary entries.
- english: a natural English translation of EXACTLY this sentence.
- words: the sentence's Chinese words in order, spelling all Chinese characters exactly. Keep clean word boundaries (split glued non-dictionary phrases like 几张 -> 几 + 张). Use entry "NAME" for character, surname+title, company, or fictional-place names (e.g. 沈念, 赵彦明, 方晴, 言桥, 华盛, 陆总, 景州). Otherwise pick the CC-CEDICT entry letter matching this sentence's reading and meaning, and ONLY the 1-2 gloss numbers that fit here. Use entry "" when the word isn't in the dictionary.
- needs_grammar: true when a learner at this sentence's level couldn't work out how the sentence means what the English says from the word glosses alone (constructions like 本来就, 把/被, result/potential complements, 是…的, 连…都, 越…越, 倒, 却, etc.). A plain 了 or question particle alone is not enough.
- grammar_focus: those constructions in a few words, else ""."""


# ---------------------------------------------------------------- URL & fetch (captions + OCR fallback)
def parse_video_id(url_or_id):
    """Extract an 11-char YouTube video ID from a URL or bare ID."""
    s = url_or_id.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", s):
        return s
    for pat in (r"[?&]v=([A-Za-z0-9_-]{11})", r"youtu\.be/([A-Za-z0-9_-]{11})",
                r"/shorts/([A-Za-z0-9_-]{11})", r"/embed/([A-Za-z0-9_-]{11})"):
        if m := re.search(pat, s):
            return m.group(1)
    raise ValueError(f"Cannot extract YouTube video ID from {url_or_id!r}")


def _clean_cue_text(s):
    s = normalize_text(s)
    return re.sub(r"\s+", " ", s).strip()


def merge_vtt_cues(raw_cues):
    """Normalize parsed VTT cues and deduplicate consecutive identical hanzi."""
    out = []
    for c in raw_cues:
        h = _clean_cue_text(c.get("hanzi", ""))
        if not CJK_RE.search(h):
            continue
        start, end = round(c["start"], 3), round(c["end"], 3)
        if end <= start:
            continue
        if out and cjk(out[-1]["hanzi"]) == cjk(h) and start - out[-1]["end"] <= 0.4:
            out[-1]["end"] = max(out[-1]["end"], end)
            if len(h) > len(out[-1]["hanzi"]):
                out[-1]["hanzi"] = h
        else:
            out.append({"start": start, "end": end, "hanzi": h, "conf": 1.0})
    return out


def _extract_hardsub_ocr(video_path, threads=4, crop_y=(0.60, 0.96)):
    """Fallback Chinese-only hardsub OCR (white/bright text with dark outline in
    vertical band `crop_y` = (y0_frac, y1_frac))."""
    import cv2
    import numpy as np
    from extract_cues import JACCARD_MIN, MEDIAN_FRAMES, MIN_SEG_S, SAMPLE_FPS, jaccard
    from ocr import make_ocr, text_rows

    ocr = make_ocr(threads)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(fps / SAMPLE_FPS))
    kernel = np.ones((11, 11), np.uint8)

    cues = []
    seg_inks, seg_start, prev_mask = [], None, None

    def close_segment(end_t):
        nonlocal seg_inks, seg_start
        if seg_start is not None and end_t - seg_start >= MIN_SEG_S and seg_inks:
            if len(seg_inks) >= 3:
                pick = np.linspace(0, len(seg_inks) - 1, min(len(seg_inks), MEDIAN_FRAMES)).astype(int)
                img = np.median(np.stack([seg_inks[i] for i in pick]), axis=0).astype(np.uint8)
            else:
                img = seg_inks[len(seg_inks) // 2]
            cols = np.where((img >= 128).sum(axis=0) >= 2)[0]
            if len(cols):
                crop = img[:, max(0, cols[0] - 16):cols[-1] + 17]
                rgb = cv2.resize(cv2.merge([crop, crop, crop]), None, fx=2.0, fy=2.0,
                                 interpolation=cv2.INTER_CUBIC)
                rows = [r for r in text_rows(ocr(rgb)) if r[3]]
                if rows:
                    hanzi = _clean_cue_text("".join(r[1].replace(" ", "") for r in rows))
                    conf = sum(r[2] for r in rows) / len(rows)
                    if CJK_RE.search(hanzi) and conf >= 0.65:
                        cues.append({"start": round(seg_start, 2), "end": round(end_t, 2),
                                     "hanzi": hanzi, "conf": round(conf, 3)})
        seg_inks, seg_start = [], None

    idx = 0
    y0f, y1f = crop_y
    while cap.grab():
        idx += 1
        if (idx - 1) % step:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        t = (idx - 1) / fps
        h = frame.shape[0]
        reg = frame[int(h * y0f):int(h * y1f)]
        gray = np.minimum(reg[:, :, 1], reg[:, :, 2])
        near_dark = cv2.dilate((gray < 140).astype(np.uint8), kernel) > 0
        ink = np.clip((gray.astype(np.float32) - 160) / 65.0, 0, 1) * 255
        ink[~near_dark] = 0
        mask = (gray >= 210) & near_dark
        if mask.sum() < 80:
            close_segment(t)
            prev_mask = None
        elif prev_mask is None or jaccard(mask, prev_mask) < JACCARD_MIN:
            close_segment(t)
            seg_start, seg_inks, prev_mask = t, [ink.astype(np.uint8)], mask
        else:
            seg_inks.append(ink.astype(np.uint8))
            prev_mask = mask
    close_segment(idx / fps)
    cap.release()
    return merge_vtt_cues(cues)


def fetch_video(vid, vdir, force_ocr=False, threads=4, crop_y=(0.60, 0.96)):
    """Fetch Chinese captions (or OCR fallback) and audio.mka into vdir."""
    vdir.mkdir(parents=True, exist_ok=True)
    status_path = vdir / "status.json"
    if status_path.exists() and (vdir / "cues.json").exists() and (vdir / "audio.mka").exists():
        st = load_json(status_path)
        if st.get("state") == "done":
            return st

    url = f"https://www.youtube.com/watch?v={vid}"
    t0 = time.time()
    meta_out = subprocess.run(
        [str(YTDLP), "--print", "%(title)s", "--print", "%(duration)s", url],
        check=True, capture_output=True, text=True,
    ).stdout.strip().splitlines()
    title = meta_out[0].strip() if meta_out else vid
    duration = float(meta_out[1]) if len(meta_out) > 1 and meta_out[1] != "NA" else 0.0

    subs_dir = vdir / "subs"
    subs_dir.mkdir(exist_ok=True)
    cues, src_kind = [], ""

    if not force_ocr:
        if not any(subs_dir.glob(f"{vid}.*.vtt")):
            subprocess.run(
                [str(YTDLP), "--skip-download", "--write-subs", "--write-auto-subs",
                 "--sub-langs", ",".join(ZH_LANGS), "--sub-format", "vtt",
                 "-o", str(subs_dir / "%(id)s.%(ext)s"), url],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        best_vtt = None
        for lang in ZH_LANGS:
            p = subs_dir / f"{vid}.{lang}.vtt"
            if p.exists() and p.stat().st_size > 100:
                best_vtt = p
                break
        if best_vtt is not None:
            cues = merge_vtt_cues(parse_vtt(best_vtt))
            src_kind = f"captions:{best_vtt.name}"

    if not cues:
        print(f"== no usable Chinese captions; downloading video for hardsub OCR ({vid})", flush=True)
        video = vdir / "video.mkv"
        if not video.exists():
            subprocess.run(
                [str(YTDLP), "-f", "bv*[height<=720][protocol^=m3u8]+ba[protocol^=m3u8]/bv*[height<=720]+ba/b[height<=720]",
                 "-N", "8", "--merge-output-format", "mkv", "-o", str(video), url],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
            )
        cues = _extract_hardsub_ocr(video, threads=threads, crop_y=crop_y)
        if not (vdir / "audio.mka").exists():
            subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-c:a", "copy",
                 str(vdir / "audio.mka"), "-y"],
                check=True,
            )
        video.unlink(missing_ok=True)
        src_kind = "ocr"
    elif not (vdir / "audio.mka").exists():
        print(f"== downloading audio track ({vid})", flush=True)
        tmp = vdir / "audio.download"
        subprocess.run(
            [str(YTDLP), "-f", "ba[protocol^=m3u8]/ba", "-N", "8", "-o", str(tmp), url],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        )
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(tmp), "-vn", "-c:a", "copy",
             str(vdir / "audio.mka"), "-y"],
            check=True,
        )
        tmp.unlink(missing_ok=True)

    if not duration and (vdir / "audio.mka").exists():
        duration = float(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(vdir / "audio.mka")],
            check=True, capture_output=True, text=True,
        ).stdout.strip())

    write_json(vdir / "cues.json", cues, ensure_ascii=False, indent=1)
    st = {
        "id": vid, "title": title, "duration": round(duration, 1),
        "source": src_kind, "cues": len(cues),
        "cues_per_min": round(len(cues) / max(duration, 1.0) * 60, 1),
        "state": "done" if cues else "empty",
        "seconds": round(time.time() - t0),
    }
    write_json(status_path, st, ensure_ascii=False, indent=1)
    return st


# ---------------------------------------------------------------- local SenseVoice ASR
def run_asr(vdir, cues, threads=4, batch=32):
    """Transcribe all cues locally with SenseVoice -> passes/asr.json."""
    out_path = pass_path(vdir, "asr.json")
    if out_path.exists():
        return load_json(out_path)
    audio_path = vdir / "audio.mka"
    if not audio_path.exists():
        return {}
    print(f"== ASR (SenseVoice): {len(cues)} cues", flush=True)
    rec = make_recognizer(threads)
    audio = load_audio(audio_path)
    rate = 16000
    result = {}
    for i in range(0, len(cues), batch):
        chunk = cues[i:i + batch]
        streams = []
        for c in chunk:
            a = int(max(0, c["start"] - PAD_BEFORE) * rate)
            b = int((c["end"] + PAD_AFTER) * rate)
            s = rec.create_stream()
            s.accept_waveform(rate, audio[a:b])
            streams.append(s)
        rec.decode_streams(streams)
        for c, s in zip(chunk, streams):
            result[cue_key(c)] = s.result.text.strip()
    write_json(out_path, result, ensure_ascii=False, indent=1)
    return result


# ---------------------------------------------------------------- Pass 1: word frequency & curation
def is_dict_word(word, dic):
    """True when `word` is an actual CC-CEDICT or HSK 3.0 headword (not a glued fragment)."""
    return word in dic.cedict or word in dic.hsk


def _dict_subwords(word, dic):
    """Split a glued non-dictionary compound (e.g. 事务部 -> 事务, 部; 合同条款 -> 合同, 条款)
    into longest-match CC-CEDICT/HSK subwords."""
    out, i, n = [], 0, len(word)
    while i < n:
        hit = next((word[i:j] for j in range(n, i, -1)
                    if (i, j) != (0, n) and is_dict_word(word[i:j], dic)), None)
        if hit:
            out.append(hit)
            i += len(hit)
        else:
            i += 1
    return out


def count_candidate_words(cues, dic, min_count=2, dict_only=True, min_gap=MIN_OCC_SPACING):
    """Count distinct well-separated occurrences (>= min_gap seconds apart) of multi-char
    words and collect up to 3 sample cues per word. Repeats inside the same sentence count once;
    glued non-dictionary jieba compounds are decomposed into real dictionary subwords."""
    counts = Counter()
    last_t = {}
    samples = {}
    for c in cues:
        h = c["hanzi"]
        t = c.get("start", 0.0)
        tokens = []
        for raw_w in dic.segment(h):
            if dict_only and len(raw_w) >= 2 and not is_dict_word(raw_w, dic):
                tokens.extend(_dict_subwords(raw_w, dic))
            else:
                tokens.append(raw_w)
        for w in dict.fromkeys(tokens):
            if len(w) < 2:
                continue
            if dict_only and not is_dict_word(w, dic):
                continue
            if w in last_t and abs(t - last_t[w]) < min_gap:
                continue
            last_t[w] = t
            counts[w] += 1
            lst = samples.setdefault(w, [])
            if len(lst) < 3 and h not in lst:
                lst.append(h)
    ranked = [(w, cnt) for w, cnt in counts.most_common() if cnt >= min_count]
    return ranked, samples


def filter_prompt(chunk, samples):
    lines = ["Classify each candidate word (keep / name / skip):", ""]
    for i, (w, cnt) in enumerate(chunk, 1):
        ex = " / ".join(samples.get(w, [])[:2])
        lines.append(f"{i}. {w} (×{cnt})  e.g. {ex}")
    return "\n".join(lines)


def build_filter_decision_req(rid, chunk, samples):
    """Build one Gemini Decision 2 request classifying up to DECISION_FILTER_CHUNK words."""
    lines = [FILTER_SYSTEM, "", "Candidate tokens:"]
    questions = {}
    for i, (w, cnt) in enumerate(chunk, 1):
        ex = " / ".join(samples.get(w, [])[:2])
        lines.append(f"#{i} {w} (×{cnt}): {ex}")
        questions[f"w{i}"] = {
            "type": "choice",
            "instructions": f"Classify token #{i} ({w}).",
            "criteria": {
                "keep": "Learnable Mandarin vocabulary word or useful compound/term.",
                "name": "Character, surname+title, company/brand, or specific place name.",
                "skip": "Glued fragment, typo/garbage, or ultra-basic pronoun/conjunction/filler.",
            },
        }
    return llm.DecisionRequest(rid, "\n".join(lines), questions)


def curate_words(vdir, cues, dic, *, top=300, min_count=2, min_hsk=0, dict_only=True,
                 decision_model=DECISION_MODEL, jobs=4, allow_api=True):
    """Rank frequent words and classify keep/name/skip via Gemini Decision 2 -> (top_words, drama_names)."""
    ranked, samples = count_candidate_words(cues, dic, min_count=min_count, dict_only=dict_only)
    pool_limit = len(ranked) if top <= 0 else min(len(ranked), max(top * 2 + 120, 800))
    pool = ranked[:pool_limit]

    fpath = pass_path(vdir, "word_filter.json")
    saved = load_json(fpath)
    word_map = saved.get("words", {}) if saved.get("version") == FILTER_VERSION else {}

    todo = [(w, cnt) for w, cnt in pool if w not in word_map]
    if todo and allow_api:
        reqs, chunks = [], {}
        for i in range(0, len(todo), DECISION_FILTER_CHUNK):
            chunk = todo[i:i + DECISION_FILTER_CHUNK]
            rid = f"f{i}"
            chunks[rid] = chunk
            reqs.append(build_filter_decision_req(rid, chunk, samples))
        print(f"== pass 1: word curation ({decision_model}): {len(todo)} words in {len(reqs)} decision call(s)",
              flush=True)

        def save_filter(results):
            for rid, answers in results.items():
                for i, (w, _) in enumerate(chunks[rid], 1):
                    ans = answers.get(f"w{i}") or {}
                    kind = ans.get("choice")
                    if kind in ("keep", "name", "skip"):
                        word_map[w] = {
                            "kind": kind,
                            "conf": round(float(ans.get("confidence", 0.0)), 4),
                        }
            write_json(fpath, {"version": FILTER_VERSION, "model": decision_model, "words": word_map},
                       ensure_ascii=False, indent=1, sort_keys=True)

        llm.run_decisions(reqs, save_filter, model=decision_model, jobs=jobs)

    def _kind(w):
        v = word_map.get(w)
        return v["kind"] if isinstance(v, dict) else v

    names = {w: "(name)" for w in word_map if _kind(w) == "name"}
    keep = []
    for w, cnt in pool:
        if _kind(w) != "keep":
            continue
        if min_hsk > 0 and dic.word_info(w)["level"] < min_hsk:
            continue
        keep.append((w, cnt))
        if top > 0 and len(keep) >= top:
            break
    return keep, names


# ---------------------------------------------------------------- Pass 2a: occurrence prefiltering (Gemini Decision 2)
OCC_GRADE_RUBRIC = """You grade candidate subtitle occurrence windows from a Chinese drama to decide whether each one yields a clean, natural, complete Mandarin example sentence for its target word.

Answer YES (noul -> 1) when the window contains a natural, self-contained spoken sentence (~6-40 Chinese characters, 1-5 contiguous cues from a single speaker) that genuinely uses the target word, even if punctuation is missing or 1-2 homophone typos can be fixed from `heard` ASR.
Answer NO (noul -> 0) when the subtitle and ASR are garbled/incoherent, the target word is a typo/false-match, or no complete natural sentence can be formed from the window."""


def _occ_id(word, occ):
    return f"{word}@{cue_key(occ['cues'][occ['indices'].index(occ['center'])])}"


def build_occ_grade_req(rid, batch, asr):
    """Build one Gemini Decision 2 request grading up to DECISION_OCC_CHUNK candidate occurrences."""
    lines = [OCC_GRADE_RUBRIC, "", "Candidate occurrences:"]
    questions = {}
    for i, (word, occ) in enumerate(batch, 1):
        lines.append(f"\n#{i} [target: {word}]")
        for ci, c in enumerate(occ["cues"]):
            mark = " *" if occ["indices"][ci] == occ["center"] else ""
            heard = asr.get(cue_key(c), "") if asr else ""
            h_part = f" | heard: {heard}" if heard else ""
            lines.append(f"  [{ci}] {c['start']:.1f}-{c['end']:.1f}s {c['hanzi']}{h_part}{mark}")
        questions[f"o{i}"] = {
            "type": "noul",
            "instructions": f"For candidate #{i} (target: {word}): does it form a clean, natural example sentence using {word}?",
        }
    return llm.DecisionRequest(rid, "\n".join(lines), questions)


def grade_occurrences(vdir, top_words, cues, asr, *, max_examples=DEFAULT_MAX_EXAMPLES,
                      occ_thresh=OCC_THRESH, decision_model=DECISION_MODEL, jobs=4, allow_api=True):
    """Grade candidate occurrences with Gemini Decision 2 -> {word: [clean_occs]}."""
    pool_k = max_examples + OCC_POOL_EXTRA
    raw_by_word = {w: find_occurrences(w, cues, asr, max_occs=pool_k) for w, _ in top_words}

    gpath = pass_path(vdir, "occ_grade.json")
    saved = load_json(gpath)
    grades = saved.get("grades", {}) if saved.get("version") == OCC_GRADE_VERSION else {}

    todo = []
    for w, _ in top_words:
        for occ in raw_by_word[w]:
            oid = _occ_id(w, occ)
            if oid not in grades:
                todo.append((w, occ))

    if todo and allow_api:
        reqs, chunks = [], {}
        for i in range(0, len(todo), DECISION_OCC_CHUNK):
            chunk = todo[i:i + DECISION_OCC_CHUNK]
            rid = f"g{i}"
            chunks[rid] = chunk
            reqs.append(build_occ_grade_req(rid, chunk, asr))
        print(f"== pass 2a: occurrence prefilter ({decision_model}): {len(todo)} occurrences in {len(reqs)} decision call(s)",
              flush=True)

        def save_grades(results):
            for rid, answers in results.items():
                for i, (w, occ) in enumerate(chunks[rid], 1):
                    ans = answers.get(f"o{i}") or {}
                    grades[_occ_id(w, occ)] = round(float(ans.get("noul", 0.0)), 4)
            write_json(gpath, {"version": OCC_GRADE_VERSION, "model": decision_model, "grades": grades},
                       ensure_ascii=False, indent=1, sort_keys=True)

        llm.run_decisions(reqs, save_grades, model=decision_model, jobs=jobs)

    filtered = {}
    for w, _ in top_words:
        scored = [(grades.get(_occ_id(w, occ), 1.0), occ) for occ in raw_by_word[w]]
        scored = [(p, occ) for p, occ in scored if p >= occ_thresh]
        scored.sort(key=lambda x: -x[0])
        filtered[w] = [occ for _, occ in scored[:max_examples]]
    return filtered, grades


# ---------------------------------------------------------------- Pass 2: multi-example pick
def _asr_sim(a, b):
    ca, cb = cjk(a), cjk(b)
    if not ca or not cb:
        return 0.5
    return difflib.SequenceMatcher(None, ca, cb).ratio()


def build_window(cues, idx, radius=WINDOW_RADIUS, max_gap=MAX_CUE_GAP):
    """Contiguous cue indices around `idx`, stopping at gaps > max_gap."""
    lo = idx
    while lo > max(0, idx - radius) and cues[lo]["start"] - cues[lo - 1]["end"] <= max_gap:
        lo -= 1
    hi = idx
    while hi < min(len(cues) - 1, idx + radius) and cues[hi + 1]["start"] - cues[hi]["end"] <= max_gap:
        hi += 1
    return list(range(lo, hi + 1))


def find_occurrences(word, cues, asr, max_occs=DEFAULT_MAX_EXAMPLES):
    """Up to `max_occs` diverse, clean occurrence windows containing `word`."""
    hits = []
    for idx, c in enumerate(cues):
        if word not in c["hanzi"]:
            continue
        win_idxs = build_window(cues, idx)
        sim = _asr_sim(c["hanzi"], asr.get(cue_key(c), "")) if asr else 0.8
        n_cjk = len(cjk(c["hanzi"]))
        len_bonus = 0.15 if 6 <= n_cjk <= 24 else 0.0
        hits.append((sim + len_bonus, idx, win_idxs))

    hits.sort(key=lambda x: (-x[0], x[1]))
    chosen = []
    for _, idx, win_idxs in hits:
        t = cues[idx]["start"]
        if any(abs(t - cues[p["center"]]["start"]) < 5.0 for p in chosen):
            continue
        chosen.append({"center": idx, "indices": win_idxs, "cues": [cues[i] for i in win_idxs]})
        if len(chosen) >= max_occs:
            break
    if len(chosen) < max_occs:
        used_centers = {p["center"] for p in chosen}
        for _, idx, win_idxs in hits:
            if idx in used_centers:
                continue
            chosen.append({"center": idx, "indices": win_idxs, "cues": [cues[i] for i in win_idxs]})
            if len(chosen) >= max_occs:
                break
    return chosen


def pick_prompt(word, count, occs, asr):
    lines = [f"Target word: {word} (appears ×{count} in drama)", ""]
    for oi, occ in enumerate(occs, 1):
        lines.append(f"Occurrence {oi}:")
        for ci, c in enumerate(occ["cues"]):
            mark = " *" if occ["indices"][ci] == occ["center"] else ""
            heard = asr.get(cue_key(c), "") if asr else ""
            h_part = f"   heard: {heard}" if heard else ""
            lines.append(f"  [{ci}] {c['start']:.1f}-{c['end']:.1f}s  {c['hanzi']}{h_part}{mark}")
        lines.append("")
    return "\n".join(lines).rstrip()


def reask_pick_prompt(first_prompt, answer, problems):
    return "\n".join([
        first_prompt, "",
        "Your previous answer:", json.dumps(answer, ensure_ascii=False), "",
        "It has these problems:", *[f"- {p}" for p in problems], "",
        "Fix all problems (or omit unusable occurrences) and return the corrected JSON.",
    ])


def validate_one_example(word, occs, ex, asr=None):
    """Validate one picked example -> (problems, resolved_or_None)."""
    occ_num = ex.get("occ", 0)
    if not (1 <= occ_num <= len(occs)):
        return [f"occ must be 1..{len(occs)}, got {occ_num}."], None
    occ = occs[occ_num - 1]
    wcues = occ["cues"]
    sc, ec = ex.get("start_cue", -1), ex.get("end_cue", -1)
    if not (0 <= sc <= ec < len(wcues)):
        return [f"Occurrence {occ_num}: start_cue..end_cue ({sc}..{ec}) out of range 0..{len(wcues) - 1}."], None

    slice_cues = wcues[sc:ec + 1]
    if len(slice_cues) > MAX_CARD_CUES:
        return [f"Occurrence {occ_num}: selected {len(slice_cues)} cues (max {MAX_CARD_CUES})."], None
    dur = slice_cues[-1]["end"] - slice_cues[0]["start"]
    if dur > MAX_CARD_SECONDS:
        return [f"Occurrence {occ_num}: clip is {dur:.1f}s (max {MAX_CARD_SECONDS}s)."], None

    hanzi = (ex.get("hanzi") or "").strip()
    probs = []
    if len(cjk(hanzi)) < MIN_CARD_CJK:
        probs.append(f"Occurrence {occ_num}: hanzi {hanzi!r} is too short (need >= {MIN_CARD_CJK} CJK).")
    if word not in hanzi:
        probs.append(f"Occurrence {occ_num}: hanzi {hanzi!r} must contain target word {word!r}.")

    raw_sub = "".join(c["hanzi"] for c in slice_cues)
    sim = _asr_sim(hanzi, raw_sub)
    if asr:
        raw_asr = "".join(asr.get(cue_key(c), "") for c in slice_cues)
        if cjk(raw_asr):
            sim = max(sim, _asr_sim(hanzi, raw_asr))
    if sim < MIN_FIDELITY:
        probs.append(
            f"Occurrence {occ_num}: hanzi {hanzi!r} diverges from cues [{sc}..{ec}] ({raw_sub!r}, sim={sim:.2f})."
        )

    resolved = {
        "occ": occ_num,
        "start": slice_cues[0]["start"],
        "end": slice_cues[-1]["end"],
        "sources": [cue_key(c) for c in slice_cues],
        "raw_hanzi": raw_sub,
        "hanzi": hanzi,
        "reason": (ex.get("reason") or "").strip(),
        "typo_fixed": cjk(hanzi) != cjk(raw_sub),
    }
    return probs, resolved


def validate_pick_multi(word, occs, result, asr=None):
    """Validate Pass-2 multi-example answer -> (problems, valid_examples)."""
    raw_exs = result.get("examples")
    if not isinstance(raw_exs, list):
        return ["Return an 'examples' array (empty if none are usable)."], []
    probs, valid, seen_occ, seen_cjk = [], [], set(), set()
    for ex in raw_exs:
        ep, res = validate_one_example(word, occs, ex, asr=asr)
        if ep or res is None:
            probs.extend(ep)
            continue
        if res["occ"] in seen_occ:
            probs.append(f"Occurrence {res['occ']} returned more than once.")
            continue
        k = cjk(res["hanzi"])
        if k in seen_cjk:
            continue
        seen_occ.add(res["occ"])
        seen_cjk.add(k)
        valid.append(res)
    return probs, valid


# ---------------------------------------------------------------- Pass 3: deduplicated 6-sentence annotation
def _sent_id(hanzi):
    return "s_" + hashlib.sha1(cjk(hanzi).encode("utf-8")).hexdigest()[:12]


def collect_unique_sentences(top_words, picks, cues, asr, dic, max_examples=DEFAULT_MAX_EXAMPLES,
                             occs_by_word=None):
    """Collect deduplicated valid sentences across all target words for Pass 3."""
    by_sid = {}
    word_examples = {}
    for word, _ in top_words:
        saved = picks.get(word)
        if not saved:
            word_examples[word] = []
            continue
        occs = (occs_by_word[word] if occs_by_word is not None
                else find_occurrences(word, cues, asr, max_occs=max_examples))
        _, valid = validate_pick_multi(word, occs, saved["raw"], asr=asr)
        word_examples[word] = valid
        for ex in valid:
            sid = _sent_id(ex["hanzi"])
            if sid not in by_sid:
                words_info = [dic.word_info(t) for t in dic.segment(ex["hanzi"])]
                lv, _, _ = sentence_level(words_info)
                by_sid[sid] = {
                    "id": sid,
                    "hanzi": ex["hanzi"],
                    "pinyin": prefetch_pinyin(ex["hanzi"], dic),
                    "level": lv,
                    "words": words_info,
                }
    return list(by_sid.values()), word_examples


def chunk_annotate(items, size=ANNOTATE_WINDOW):
    return [items[i:i + size] for i in range(0, len(items), size)]


def _annotate_dict_words(w, dic):
    ws = [x["word"] for c in w for x in c["words"]]
    ws += [y for x in ws for y in dic.glued(x)]
    return list(dict.fromkeys(ws))


def annotate_window_prompt(w, dic, title):
    lines = [f"Drama: {title}", ""]
    for n, c in enumerate(w, 1):
        lines += [
            f"#{n} {c['hanzi']}",
            f"   pinyin: {c['pinyin']}",
            f"   level: {level_name(c['level'])}   words: {' '.join(x['word'] for x in c['words'])}",
        ]
    lines += ["", "Dictionary:"] + [dic.describe(x) for x in _annotate_dict_words(w, dic)]
    return "\n".join(lines)


def index_saved_annotations(ann_saved):
    """Flatten passes/annotate.json windows -> {sent_id: (card_dict, attempt)} so
    already-annotated sentences survive window re-chunking when words are added/dropped."""
    by_sid = {}
    for saved in ann_saved.values():
        keys = saved.get("keys") or []
        cards = (saved.get("raw") or {}).get("cards") or []
        if len(keys) != len(cards):
            continue
        attempt = saved.get("attempt", 1)
        for sid, g in zip(keys, cards):
            prev = by_sid.get(sid)
            if prev is None or attempt >= prev[1]:
                by_sid[sid] = (g, attempt)
    return by_sid


def resolve_annotations(items, ann_saved, grammar_saved, dic):
    """Fold passes/annotate.json + passes/grammar.json -> {sent_id: annotated_sent}."""
    by_sid = index_saved_annotations(ann_saved)
    out = {}
    for src in items:
        found = by_sid.get(src["id"])
        g, attempt = found if found else ({}, 1)
        allow_blank = attempt >= 2
        hanzi = src["hanzi"]
        py = _resolve_pinyin(src, g)
        english = (g.get("english") or "").strip()
        ws = _norm_words(g.get("words") or [])
        if allow_blank and ws and "".join(x["w"] for x in ws) == cjk(hanzi):
            expanded = []
            for x in ws:
                if x.get("entry") != "NAME" and not dic.candidates(x["w"]) and dic.glued(x["w"]):
                    expanded.extend(_split_glued(x["w"], dic))
                else:
                    expanded.append(x)
            ws = expanded

        wprobs = []
        if ws and "".join(x["w"] for x in ws) == cjk(hanzi):
            wprobs, words = _check_words(ws, dic, allow_blank=allow_blank)
        else:
            words = dic.default_words(hanzi)
            if ws:
                wprobs = ["words don't spell the hanzi"]

        for row in words:
            row["exact_level"] = dic.exact_hsk_level(row["word"])

        fail = []
        if found is None:
            fail.append("not annotated yet")
        if not english:
            fail.append("no English")
        if not py or not pinyin_fits(hanzi, py):
            fail.append("pinyin doesn't fit the hanzi")
        if "".join(x["word"] for x in words) != cjk(hanzi):
            fail.append("words don't spell the hanzi")
        elif wprobs:
            fail.extend(wprobs)
        elif mism := reading_mismatches(py, words, hanzi):
            fail.append("readings differ from pinyin: " + ", ".join(f"{ch} {p}/{e}" for ch, p, e in mism))

        lv, has_name, learnable = sentence_level(words)
        entry = {
            "id": src["id"],
            "hanzi": hanzi,
            "pinyin": py,
            "english": english,
            "words": words,
            "level": lv,
            "has_name": has_name,
            "needs_grammar": bool(g.get("needs_grammar")),
            "grammar_focus": (g.get("grammar_focus") or "").strip(),
            "learnable": learnable,
            "fail": "; ".join(fail) or None,
        }
        gram = grammar_saved.get(src["id"])
        if gram and gram.get("note") and gram.get("hanzi") == hanzi:
            entry["grammar"] = gram["note"]
        out[src["id"]] = entry
    return out


# ---------------------------------------------------------------- Finalize & build decks
def finalize_vocab(vdir, top_words, cues, asr, dic, max_examples=DEFAULT_MAX_EXAMPLES,
                   min_examples=DEFAULT_MIN_EXAMPLES, dict_only=True, occs_by_word=None):
    """Deterministically assemble multi-example word cards -> cards.json."""
    picks = load_json(pass_path(vdir, "pick.json"))
    ann = load_json(pass_path(vdir, "annotate.json"))
    grammar = load_json(pass_path(vdir, "grammar.json"))

    sent_items, word_examples = collect_unique_sentences(
        top_words, picks, cues, asr, dic, max_examples=max_examples, occs_by_word=occs_by_word
    )
    annotated = resolve_annotations(sent_items, ann, grammar, dic)

    cards = []
    for rank, (word, count) in enumerate(top_words, 1):
        winfo = dic.word_info(word)
        if dict_only and not is_dict_word(word, dic):
            cards.append({"rank": rank, "target": word, "count": count,
                          "skip": "not in dictionary", "fail": None, "examples": []})
            continue
        raw_exs = word_examples.get(word, [])
        if word not in picks:
            cards.append({"rank": rank, "target": word, "count": count,
                          "skip": None, "fail": "not picked yet", "examples": []})
            continue
        if not raw_exs:
            cards.append({"rank": rank, "target": word, "count": count,
                          "skip": "no clean occurrence", "fail": None, "examples": []})
            continue

        kept_exs, ex_fails = [], []
        for ex in raw_exs:
            sid = _sent_id(ex["hanzi"])
            a = annotated.get(sid)
            if not a:
                ex_fails.append("missing annotation")
                continue
            if a["fail"]:
                ex_fails.append(a["fail"])
                continue
            kept_exs.append({
                "id": sid,
                "start": ex["start"],
                "end": ex["end"],
                "sources": ex["sources"],
                "raw_hanzi": ex["raw_hanzi"],
                "hanzi": a["hanzi"],
                "pinyin": a["pinyin"],
                "english": a["english"],
                "words": a["words"],
                "level": a["level"],
                "has_name": a["has_name"],
                "typo_fixed": ex["typo_fixed"],
                "reason": ex["reason"],
                **({"grammar": a["grammar"]} if a.get("grammar") else {}),
            })

        if not kept_exs:
            cards.append({"rank": rank, "target": word, "count": count,
                          "skip": None, "fail": ex_fails[0] if ex_fails else "no annotated examples",
                          "examples": []})
            continue

        if len(kept_exs) < min_examples:
            cards.append({"rank": rank, "target": word, "count": count,
                          "skip": f"fewer than {min_examples} distinct examples",
                          "fail": None, "examples": kept_exs})
            continue

        # Prefer contextual pinyin/gloss of the target word from its first matching breakdown row
        t_py, t_gloss = winfo["pinyin"], winfo["gloss"]
        for ex in kept_exs:
            hit = next((x for x in ex["words"] if x["word"] == word and x.get("gloss")), None)
            if hit:
                t_py, t_gloss = hit["pinyin"], hit["gloss"]
                break

        cards.append({
            "id": f"w{rank:03d}_{word}",
            "rank": rank,
            "target": word,
            "count": count,
            "target_pinyin": t_py,
            "target_gloss": t_gloss,
            "target_level": dic.exact_hsk_level(word),
            "examples": kept_exs,
            "skip": None,
            "fail": None,
        })

    write_json(vdir / "cards.json", cards, ensure_ascii=False, indent=1)
    return cards, sent_items, annotated


def _highlight_target(hanzi_html, target):
    """Wrap occurrences of `target` outside HTML tags in <span class='hl'>."""
    if not target:
        return hanzi_html
    esc_t = re.escape(html.escape(target))
    # Split on HTML tags so we never corrupt tag attributes
    parts = re.split(r"(<[^>]+>)", hanzi_html)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(esc_t, lambda m: f"<span class='hl'>{m.group(0)}</span>", parts[i])
    return "".join(parts)


def _example_breakdown_html(ex, target):
    rows, seen = [], set()
    for w in ex["words"]:
        if w["word"] in seen:
            continue
        seen.add(w["word"])
        ex_lv = w.get("exact_level", w["level"])
        if w["is_name"] and ex_lv == UNKNOWN:
            lv = "name"
        elif ex_lv == UNKNOWN or ex_lv <= 0:
            lv = "—"
        else:
            lv = f"HSK{'7-9' if ex_lv == 7 else ex_lv}"
        word_html = html.escape(w["word"])
        if w["is_name"]:
            word_html = f"<span class='name'>{word_html}</span>"
        is_target = bool(target) and (w["word"] == target or target in w["word"])
        cls = " class='target'" if is_target else ""
        rows.append(f"<tr{cls}><td>{word_html}</td><td>{html.escape(w['pinyin'])}</td>"
                    f"<td class='lv'>{lv}</td><td>{html.escape(w['gloss'])}</td></tr>")
    return "<table class='breakdown'>" + "".join(rows) + "</table>"


def _fmt_level_badge(lv):
    if lv == UNKNOWN:
        return "Non-HSK"
    if lv <= 0:
        return ""
    return f"HSK{'7-9' if lv == 7 else lv}"


def _deck_id(name):
    return int(hashlib.sha1(name.encode()).hexdigest()[:12], 16)


def _fmt_ts(sec):
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def build_vocab_package(vdir, cards, slug, title, out_path, speed=1.0, jobs=8):
    """Build one .apkg with Reading and Listening multi-example subdecks."""
    slow = speed != 1.0
    deck_title = f"{title} {speed:g}x" if slow else title
    clip_suffix = f"_{str(speed).replace('.', '')}x" if slow else ""
    read_name = f"{deck_title}::Reading"
    listen_name = f"{deck_title}::Listening"
    read_deck = genanki.Deck(_deck_id(read_name), read_name)
    listen_deck = genanki.Deck(_deck_id(listen_name), listen_name)

    audio_path = vdir / "audio.mka"
    has_audio = audio_path.exists()
    clips, media = [], []
    kept = 0
    total_exs = 0
    vid = vdir.name

    for c in cards:
        if c.get("skip") or c.get("fail") or not c.get("examples"):
            continue
        target = c["target"]
        front_lines, back_blocks, all_sounds = [], [], []
        has_typo, has_gram = False, False

        for ex in c["examples"]:
            sound = ""
            if has_audio:
                cname = f"{vid}_{int(ex['start'] * 100):07d}_{int(ex['end'] * 100):07d}{clip_suffix}.mp3"
                clip = vdir / "clips" / cname
                clips.append((audio_path, ex["start"], ex["end"], clip, speed))
                media.append(str(clip))
                sound = f"[sound:{clip.name}]"
                all_sounds.append(sound)

            marked = _highlight_target(mark_names(ex), target)
            front_lines.append(f"<div class='ex-front'>{marked}</div>")

            audio_span = f"<span class='ex-audio'>{sound}</span>" if sound else ""
            gram_html = (f"<div class='grammar'>{html.escape(ex['grammar']).replace(chr(10), '<br>')}</div>"
                         if ex.get("grammar") else "")
            bd_html = (f"<details class='bd'><summary>Breakdown · @{_fmt_ts(ex['start'])}</summary>"
                       f"{_example_breakdown_html(ex, target)}</details>")
            back_blocks.append(
                f"<div class='ex-block'>"
                f"<div class='ex-hanzi'>{audio_span}{marked}</div>"
                f"<div class='ex-pinyin'>{html.escape(ex['pinyin'])}</div>"
                f"<div class='ex-english'>{html.escape(ex['english'])}</div>"
                f"{gram_html}{bd_html}</div>"
            )
            has_typo |= bool(ex.get("typo_fixed"))
            has_gram |= bool(ex.get("grammar"))

        lv_badge = _fmt_level_badge(c["target_level"])
        meta_html = (
            f"{html.escape(c['target_pinyin'])}"
            + (f" · <span class='gloss'>{html.escape(c['target_gloss'])}</span>" if c.get("target_gloss") else "")
            + (f"<span class='lv'>({lv_badge})</span>" if lv_badge else "")
        )
        n_ex = len(c["examples"])
        src_line = (f"{html.escape(title)} · #{c['rank']} {html.escape(target)} "
                    f"(×{c['count']}) · {n_ex} example{'s' if n_ex != 1 else ''}")

        fields = [
            html.escape(target),
            meta_html,
            "".join(front_lines),
            "".join(back_blocks),
            "".join(all_sounds),
            src_line,
        ]
        band = level_name(c["target_level"])
        tags = [f"vocab::{slug}", f"level::{band}", f"word::{target}", f"examples::{n_ex}", "rev::2"]
        if has_typo:
            tags.append("cleanup::typo_fixed")
        if has_gram:
            tags.append("cleanup::grammar")
        if slow:
            tags.append(f"speed::{speed:g}x")

        guid_sfx = f"_{speed:g}x" if slow else ""
        read_deck.add_note(genanki.Note(
            model=VOCAB_READ_MODEL, fields=fields,
            guid=genanki.guid_for("vocab_multi_read" + guid_sfx, slug, target),
            tags=tags,
        ))
        if has_audio:
            listen_deck.add_note(genanki.Note(
                model=VOCAB_LISTEN_MODEL, fields=fields,
                guid=genanki.guid_for("vocab_multi_listen" + guid_sfx, slug, target),
                tags=tags,
            ))
        kept += 1
        total_exs += n_ex

    if clips:
        unique_clips = list({job[3]: job for job in clips}.values())
        with ThreadPoolExecutor(jobs) as pool:
            list(pool.map(lambda job: slice_audio(*job), unique_clips))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    decks = [read_deck, listen_deck] if has_audio else [read_deck]
    pkg = genanki.Package(decks)
    pkg.media_files = sorted(set(media))
    pkg.write_to_file(str(out_path))
    print(f"wrote {out_path} ({kept} Reading" + (f" + {kept} Listening" if has_audio else "")
          + f" word cards, {total_exs} total examples)")
    return out_path


def write_summary(slug, title, status, cards, names, out_path):
    kept = [c for c in cards if not c.get("skip") and not c.get("fail") and c.get("examples")]
    skipped = [c for c in cards if c.get("skip")]
    failed = [c for c in cards if c.get("fail")]
    total_exs = sum(len(c["examples"]) for c in kept)
    avg_exs = total_exs / max(len(kept), 1)
    typos = sum(1 for c in kept for e in c["examples"] if e.get("typo_fixed"))
    grams = sum(1 for c in kept for e in c["examples"] if e.get("grammar"))

    md = [
        f"# {title} — Multi-Example Vocab Deck Summary", "",
        f"- Video: `https://www.youtube.com/watch?v={status.get('id', '')}` ({_fmt_ts(status.get('duration', 0))})",
        f"- Source: `{status.get('source', '')}` ({status.get('cues', 0)} cues)",
        f"- Detected drama names ({len(names)}): {', '.join(sorted(names)[:30])}", "",
        "| Metric | Count |", "|---|---|",
        f"| Target words | {len(cards)} |",
        f"| Kept word cards | {len(kept)} |",
        f"| Total example sentences | {total_exs} (avg {avg_exs:.1f}/word) |",
        f"| Dropped words (no clean occurrence) | {len(skipped)} |",
        f"| Failed validation | {len(failed)} |",
        f"| Subtitle typos fixed | {typos} |",
        f"| Grammar notes | {grams} |",
        "", "## Sample top word cards", "",
        "| # | Word | × | Examples | First example |", "|---|---|---:|---:|---|",
    ]
    for c in kept[:25]:
        ex0 = c["examples"][0]
        md.append(f"| {c['rank']} | {c['target']} | {c['count']} | {len(c['examples'])} | {ex0['hanzi']} ({ex0['english']}) |")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")


# ---------------------------------------------------------------- CLI
def _est_tokens(text):
    n_cjk = len(CJK_RE.findall(text))
    n_other = len(text) - n_cjk
    return int(n_cjk * 1.15 + n_other * 0.30)


def main():
    ap = argparse.ArgumentParser(description="Build top-N multi-example vocab flashcards from a YouTube video/drama")
    ap.add_argument("video", help="YouTube URL or 11-char video ID")
    ap.add_argument("--slug", help="output deck slug (default: video ID)")
    ap.add_argument("--title", help="Anki deck title (default: YouTube video title)")
    ap.add_argument("--top", type=int, default=300, help="max words to target; 0 = all matching (default: 300)")
    ap.add_argument("--max-examples", type=int, default=DEFAULT_MAX_EXAMPLES,
                    help="max example sentences per word card (default: 5)")
    ap.add_argument("--min-examples", type=int, default=DEFAULT_MIN_EXAMPLES,
                    help="minimum distinct example sentences required per word card (default: 2)")
    ap.add_argument("--allow-non-dict", action="store_true",
                    help="allow target words not in CC-CEDICT or HSK 3.0")
    ap.add_argument("--min-count", type=int, default=2, help="minimum distinct occurrences of a word (default: 2)")
    ap.add_argument("--min-hsk", type=int, default=0, help="minimum HSK level, 0 = all levels (default: 0)")
    ap.add_argument("--ocr", action="store_true", help="force hardsub OCR even if captions exist")
    ap.add_argument("--ocr-crop", default="0.60,0.96",
                    help="vertical crop fraction y0,y1 for hardsub OCR (default: 0.60,0.96)")
    ap.add_argument("--sync", action="store_true", help="use synchronous Claude calls instead of Message Batches")
    ap.add_argument("--limit", type=int, help="process only the first N top words (implies --sync)")
    ap.add_argument("--jobs", type=int, default=8, help="parallel API/clip workers")
    ap.add_argument("--threads", type=int, default=4, help="ASR/OCR CPU threads")
    ap.add_argument("--decision-model", default=DECISION_MODEL,
                    help="Gemini Decision model for Pass 1 word curation & Pass 2a occurrence prefiltering")
    ap.add_argument("--occ-thresh", type=float, default=OCC_THRESH,
                    help="minimum Gemini Decision probability to keep a candidate occurrence (default: 0.55)")
    ap.add_argument("--pick-backend", default=HAIKU_BACKEND, help="backend for Pass 2b sentence stitching")
    ap.add_argument("--backend", default=HAIKU_BACKEND, help="backend for Pass 3 card annotation")
    ap.add_argument("--grammar-backend", default=SONNET_BACKEND)
    ap.add_argument("--stop-after", choices=("filter", "grade", "pick", "annotate"),
                    help="stop after the given pass")
    ap.add_argument("--no-asr", action="store_true", help="skip local SenseVoice ASR")
    ap.add_argument("--no-grammar", action="store_true", help="skip Sonnet grammar notes")
    ap.add_argument("--no-slow", action="store_true", help="skip 0.5x deck")
    ap.add_argument("--build-only", action="store_true", help="finalize and build .apkg from existing passes")
    ap.add_argument("--dry-run", action="store_true", help="print sample prompts & token estimates (no API calls)")
    ap.add_argument("--out-dir", type=Path, default=DECKS_DIR)
    args = ap.parse_args()

    vid = parse_video_id(args.video)
    vdir = VOCAB_VIDEOS_DIR / vid
    crop_y = tuple(map(float, args.ocr_crop.split(",")))
    status = fetch_video(vid, vdir, force_ocr=args.ocr, threads=args.threads, crop_y=crop_y)
    if status.get("state") != "done":
        sys.exit(f"failed to extract cues for {vid}: {status}")

    cues = load_json(vdir / "cues.json", [])
    title = args.title or status.get("title") or vid
    slug = args.slug or vid
    sync = bool(args.sync or args.limit)

    asr = {} if args.no_asr else run_asr(vdir, cues, threads=args.threads)
    base_dic = Dictionary()

    dict_only = not args.allow_non_dict
    if args.dry_run:
        ranked, samples = count_candidate_words(cues, base_dic, min_count=args.min_count, dict_only=dict_only)
        pool = ranked[:min(len(ranked), max(args.top * 2 + 120, 800))]
        n_filter = (len(pool) + DECISION_FILTER_CHUNK - 1) // DECISION_FILTER_CHUNK
        f_tok = sum(_est_tokens(build_filter_decision_req(f"f{i}", pool[i:i + DECISION_FILTER_CHUNK], samples).input)
                    for i in range(0, len(pool), DECISION_FILTER_CHUNK)) + len(pool) * 28
        est_occs = args.top * (args.max_examples + OCC_POOL_EXTRA)
        n_grade = (est_occs + DECISION_OCC_CHUNK - 1) // DECISION_OCC_CHUNK
        est_sents = int(args.top * min(args.max_examples, 2.8))
        n_ann = (est_sents + ANNOTATE_WINDOW - 1) // ANNOTATE_WINDOW
        print("=== DRY RUN (0 API calls) ===")
        print(f"Cues: {len(cues)} | Multi-char words (>={args.min_count}x): {len(ranked)} | Max examples/word: {args.max_examples}")
        print(f"Pass 1 (word filter, {args.decision_model}): {n_filter} call(s), ~{f_tok:,} in tok, 0 out tok")
        print(f"Pass 2a (occ prefilter, {args.decision_model}): ~{n_grade} call(s), ~{est_occs*110:,} in tok, 0 out tok")
        print(f"Pass 2b (stitch clean occs, {args.pick_backend}): <= {args.top} calls")
        print(f"Pass 3 (annotate 6/win, {args.backend}): ~{n_ann} calls (~{est_sents} unique sents)")
        if not args.no_grammar:
            est_g = int(est_sents * 0.22)
            print(f"Pass 4 (grammar, {args.grammar_backend}): ~{est_g} calls")
        return

    top_words, names = curate_words(
        vdir, cues, base_dic, top=args.top, min_count=args.min_count,
        min_hsk=args.min_hsk, dict_only=dict_only,
        decision_model=args.decision_model, jobs=args.jobs, allow_api=not args.build_only,
    )
    if args.limit:
        top_words = top_words[:args.limit]
    dic = Dictionary(names=names)
    print(f"== target vocab: {len(top_words)} words, {len(names)} drama names detected", flush=True)
    if args.stop_after == "filter":
        return

    filtered_occs, _ = grade_occurrences(
        vdir, top_words, cues, asr, max_examples=args.max_examples,
        occ_thresh=args.occ_thresh, decision_model=args.decision_model, jobs=args.jobs,
        allow_api=not args.build_only,
    )
    words_surviving = sum(1 for v in filtered_occs.values() if v)
    total_surviving = sum(len(v) for v in filtered_occs.values())
    print(f"== pass 2a summary: {words_surviving}/{len(top_words)} words have clean occurrences "
          f"({total_surviving} total candidate occurrences >= {args.occ_thresh})", flush=True)
    if args.stop_after == "grade":
        return

    if not args.build_only:
        p_backend = llm.sync_backend(args.pick_backend) if sync else args.pick_backend
        h_backend = llm.sync_backend(args.backend) if sync else args.backend

        # Pass 2b: Stitch & fix clean sentences per target word
        ppath = pass_path(vdir, "pick.json")
        picks = load_json(ppath)
        occ_cache = {}
        reqs = []
        for w, cnt in top_words:
            occs = filtered_occs.get(w, [])
            occ_cache[w] = (cnt, occs)
            if not occs:
                picks.setdefault(w, {"version": PICK_VERSION, "attempt": 1, "raw": {"examples": []}})
                continue
            s = picks.get(w)
            if not s or s.get("version") != PICK_VERSION:
                reqs.append(llm.Request(w, PICK_SYSTEM, pick_prompt(w, cnt, occs, asr), PICK_SCHEMA))

        pick_attempt = [1]

        def save_picks(results):
            unclaimed = []
            for w, res in results.items():
                if w not in occ_cache:
                    unclaimed.append(w)
                    continue
                picks[w] = {"version": PICK_VERSION, "attempt": pick_attempt[0], "raw": res}
            write_json(ppath, picks, ensure_ascii=False, indent=1, sort_keys=True)
            return unclaimed

        print(f"== pass 2: pick examples ({p_backend}): {len(reqs)} of {len(top_words)} words", flush=True)
        llm.run(reqs, p_backend, save_picks, effort="low", jobs=args.jobs,
                state=state_path(f"vocab_pick_{slug}.json"))

        reask_picks = []
        for w, cnt in top_words:
            s = picks.get(w)
            if not s or s.get("version") != PICK_VERSION or s.get("attempt", 1) >= 2:
                continue
            _, occs = occ_cache[w]
            if not occs:
                continue
            probs, _ = validate_pick_multi(w, occs, s["raw"], asr=asr)
            if probs:
                first = pick_prompt(w, cnt, occs, asr)
                reask_picks.append(llm.Request(w, PICK_SYSTEM, reask_pick_prompt(first, s["raw"], probs), PICK_SCHEMA))
        if reask_picks:
            print(f"== pass 2 re-ask ({p_backend}): {len(reask_picks)} words", flush=True)
            pick_attempt[0] = 2
            llm.run(reask_picks, p_backend, save_picks, effort="low", jobs=args.jobs,
                    state=state_path(f"vocab_pick_reask_{slug}.json"))

        sent_items, word_examples = collect_unique_sentences(
            top_words, picks, cues, asr, dic, max_examples=args.max_examples, occs_by_word=filtered_occs
        )
        words_with_exs = sum(1 for v in word_examples.values() if v)
        total_links = sum(len(v) for v in word_examples.values())
        print(f"== pass 2 summary: {words_with_exs}/{len(top_words)} words kept, "
              f"{total_links} examples ({len(sent_items)} unique sentences)", flush=True)
        if args.stop_after == "pick":
            return

        # Pass 3: Annotate only sentences not already saved by sent_id
        apath = pass_path(vdir, "annotate.json")
        ann_saved = load_json(apath)
        already_ann = index_saved_annotations(ann_saved)
        todo_sents = [c for c in sent_items if c["id"] not in already_ann]
        wins = chunk_annotate(todo_sents)
        win_by_id = {w[0]["id"]: w for w in wins}
        ann_reqs = [
            llm.Request(w[0]["id"], ANNOTATE_SYSTEM, annotate_window_prompt(w, dic, title), ANNOTATE_SCHEMA)
            for w in wins
        ]

        ann_attempt = [1]

        def save_ann(results):
            unclaimed = []
            for wid, res in results.items():
                if wid not in win_by_id:
                    unclaimed.append(wid)
                    continue
                ann_saved[wid] = {
                    "keys": [c["id"] for c in win_by_id[wid]], "version": ANNOTATE_VERSION,
                    "attempt": ann_attempt[0], "raw": res,
                }
            write_json(apath, ann_saved, ensure_ascii=False, indent=1, sort_keys=True)
            return unclaimed

        print(f"== pass 3: annotate sentences ({h_backend}): {len(ann_reqs)} of {len(wins)} windows ({len(sent_items)} unique sents)", flush=True)
        llm.run(ann_reqs, h_backend, save_ann, effort="low", jobs=args.jobs,
                state=state_path(f"vocab_annotate_{slug}.json"))

        ann_reask = []
        for w in wins:
            wid, keys = w[0]["id"], [c["id"] for c in w]
            s = ann_saved.get(wid)
            if not s or s.get("keys") != keys or s.get("version") != ANNOTATE_VERSION or s.get("attempt", 1) >= 2:
                continue
            if probs := annotate_window_problems(w, s["raw"], dic):
                first = annotate_window_prompt(w, dic, title)
                ann_reask.append(llm.Request(wid, ANNOTATE_SYSTEM, reask_annotate_prompt(first, w, s["raw"], probs, dic), ANNOTATE_SCHEMA))
        if ann_reask:
            print(f"== pass 3 re-ask ({h_backend}): {len(ann_reask)} windows", flush=True)
            ann_attempt[0] = 2
            llm.run(ann_reask, h_backend, save_ann, effort="low", jobs=args.jobs,
                    state=state_path(f"vocab_annotate_reask_{slug}.json"))

        cards, _, annotated = finalize_vocab(
            vdir, top_words, cues, asr, dic, max_examples=args.max_examples,
            min_examples=args.min_examples, dict_only=dict_only, occs_by_word=filtered_occs
        )
        if args.stop_after == "annotate":
            return

        # Pass 4: Grammar notes (Sonnet 5.5) on deduplicated sentences needing notes
        if not args.no_grammar:
            gpath = pass_path(vdir, "grammar.json")
            gdone = load_json(gpath)
            greqs, ginfo = [], {}
            for sid, s in annotated.items():
                if not s.get("needs_grammar") or s.get("fail") or not s.get("learnable"):
                    continue
                if (gdone.get(sid) or {}).get("hanzi") == s["hanzi"]:
                    continue
                ginfo[sid] = s
                greqs.append(llm.Request(sid, GRAMMAR_SYSTEM, grammar_prompt(s, "", "", ""), GRAMMAR_SCHEMA))
            print(f"== pass 4: grammar notes ({args.grammar_backend}): {len(greqs)} sentences", flush=True)
            if greqs:
                def save_gram(results):
                    unclaimed = []
                    for sid, v in results.items():
                        if sid not in ginfo:
                            unclaimed.append(sid)
                            continue
                        gdone[sid] = {"hanzi": ginfo[sid]["hanzi"], "note": v["note"].strip()}
                    write_json(gpath, gdone, ensure_ascii=False, indent=1, sort_keys=True)
                    return unclaimed

                g_backend = llm.sync_backend(args.grammar_backend) if sync else args.grammar_backend
                llm.run(greqs, g_backend, save_gram, effort="low", jobs=args.jobs,
                        state=state_path(f"vocab_grammar_{slug}.json"))

    cards, _, _ = finalize_vocab(
        vdir, top_words, cues, asr, dic, max_examples=args.max_examples,
        min_examples=args.min_examples, dict_only=dict_only, occs_by_word=filtered_occs
    )
    kept = sum(not c.get("skip") and not c.get("fail") and bool(c.get("examples")) for c in cards)
    skipped = sum(bool(c.get("skip")) for c in cards)
    failed = sum(bool(c.get("fail")) for c in cards)
    print(f"== finalized: {kept} word cards kept, {skipped} dropped, {failed} failed (of {len(cards)})", flush=True)

    out_path = args.out_dir / f"{slug}.apkg"
    build_vocab_package(vdir, cards, slug, title, out_path, speed=1.0, jobs=args.jobs)
    if not args.no_slow and (vdir / "audio.mka").exists():
        slow_out = out_path.with_name(f"{out_path.stem}_0.5x{out_path.suffix}")
        build_vocab_package(vdir, cards, slug, title, slow_out, speed=0.5, jobs=args.jobs)
    write_summary(slug, title, status, cards, names, REPORTS / f"{slug}_summary.md")


if __name__ == "__main__":
    main()
