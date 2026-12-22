#!/usr/bin/env python3
"""YouTube video/drama -> Top-N multi-example vocabulary flashcards (.apkg).

usage:
  vocab_deck.py URL_OR_ID [--slug NAME] [--title TITLE] [--top 300]
                [--max-examples 5] [--min-count 2] [--min-hsk 0] [--ocr]
                [--stop-after filter|grade|pick|annotate] [--sync] [--limit N]
                [--no-asr] [--no-grammar] [--no-slow] [--build-only] [--dry-run]
"""
import argparse
import difflib
import hashlib
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402
from annotate import (  # noqa: E402
    format_annotate_window, index_annotations, reask_prompt, resolve_annotated_card, run_annotate_windows,
)
from asr import transcribe_video  # noqa: E402
from captions import parse_vtt  # noqa: E402
from decks import (  # noqa: E402
    VOCAB_CSS, build_with_slow, build_word_package, format_timestamp, highlight_target as _highlight_target,
)
from dictionary import Dictionary, sentence_level  # noqa: E402
from extract_cues import extract  # noqa: E402
from formats.hardsub_cjk import HardsubCjkFormat  # noqa: E402
from grammar import collect_grammar_entries, known_grammar_text, run_grammar_pass  # noqa: E402
from media import (  # noqa: E402
    download_audio, download_video, download_vtts, extract_audio, parse_video_id, probe_duration, youtube_url,
)
from ocr import make_ocr  # noqa: E402
from paths import CJK_RE, DECKS_DIR, REPORTS, VIDEOS, YTDLP, cjk, cue_key, load_json, pass_path, state_path, write_json  # noqa: E402
from pinyin import normalize_text, prefetch_pinyin  # noqa: E402

VOCAB_VIDEOS_DIR = VIDEOS / "vocab"
DECISION_MODEL = llm.DECISION_MODEL
HAIKU_BACKEND = llm.HAIKU_BACKEND
SONNET_BACKEND = llm.SONNET_BACKEND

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
    "properties": {"examples": {"type": "array", "items": {
        "type": "object",
        "properties": {"occ": {"type": "integer"}, "start_cue": {"type": "integer"}, "end_cue": {"type": "integer"},
                       "hanzi": {"type": "string"}, "reason": {"type": "string"}},
        "required": ["occ", "start_cue", "end_cue", "hanzi", "reason"], "additionalProperties": False,
    }}},
    "required": ["examples"], "additionalProperties": False,
}

ANNOTATE_SYSTEM = """You annotate Mandarin sentences from a Chinese drama for an English-speaking learner's flashcards.

You receive numbered sentences (#1..#N), each with prefetched `pinyin` and CC-CEDICT dictionary entries. Return EXACTLY one entry per numbered sentence, in order (matching `i`), keeping each sentence's hanzi unchanged.

For each sentence:
- i: the sentence's number (1..N).
- fixed_pinyin: "" when the given prefetched `pinyin` is already accurate. Otherwise write the full corrected pinyin line — fix wrong polyphone readings (地 dì->de, 得 dé->de, 长 cháng->zhǎng, 还 hái->huán, 行 xíng->háng, 着 zhe->zháo, 了 le->liǎo), spoken numbers (2,000 -> liǎngqiān, 6年 -> liù nián), wrong neutral tones, proper-name capitalization, or broken word splits; do NOT rewrite for trivial spacing. Must match every character of hanzi and agree with your chosen dictionary entries.
- english: a natural English translation of EXACTLY this sentence.
- words: the sentence's Chinese words in order, spelling all Chinese characters exactly. Keep clean word boundaries (split glued non-dictionary phrases like 几张 -> 几 + 张). Use entry "NAME" for character, surname+title, company, or fictional-place names (e.g. 沈念, 赵彦明, 方晴, 言桥, 华盛, 陆总, 景州). Otherwise pick the CC-CEDICT entry letter matching this sentence's reading and meaning, and ONLY the 1-2 gloss numbers that fit here. Use entry "" when the word isn't in the dictionary.
- needs_grammar: true when an intermediate learner (~3000 words, who already knows """ + known_grammar_text() + """ when used normally) would struggle to map the words onto the sentence's STRUCTURE even with glosses and English (dropped subject/object/verb of saying, omitted conditional, non-English word order, clause used as a noun, unclear predicate, false starts/fillers mid-sentence, classical compression, or a known pattern used unusually). False if straightforward or only normal known patterns.
- grammar_focus: those structural issues or constructions in a few words, else ""."""

OCC_GRADE_RUBRIC = """You grade candidate subtitle occurrence windows from a Chinese drama to decide whether each one yields a clean, natural, complete Mandarin example sentence for its target word.

Answer YES (noul -> 1) when the window contains a natural, self-contained spoken sentence (~6-40 Chinese characters, 1-5 contiguous cues from a single speaker) that genuinely uses the target word, even if punctuation is missing or 1-2 homophone typos can be fixed from `heard` ASR.
Answer NO (noul -> 0) when the subtitle and ASR are garbled/incoherent, the target word is a typo/false-match, or no complete natural sentence can be formed from the window."""


# ---------------------------------------------------------------- Fetch & ASR
def merge_vtt_cues(raw_cues):
    """Normalize parsed VTT/OCR cues and deduplicate consecutive identical hanzi."""
    out = []
    for c in raw_cues:
        h = re.sub(r"\s+", " ", normalize_text(c.get("hanzi", ""))).strip()
        start, end = round(c["start"], 3), round(c["end"], 3)
        conf = c.get("conf", 1.0)
        if not CJK_RE.search(h) or end <= start:
            continue
        if out and cjk(out[-1]["hanzi"]) == cjk(h) and start - out[-1]["end"] <= 0.4:
            out[-1]["end"] = max(out[-1]["end"], end)
            out[-1]["conf"] = max(out[-1]["conf"], conf)
            if len(h) > len(out[-1]["hanzi"]):
                out[-1]["hanzi"] = h
        else:
            out.append({"start": start, "end": end, "hanzi": h, "conf": conf})
    return out


def fetch_video(vid, vdir, force_ocr=False, threads=4, crop_y=(0.60, 0.96)):
    """Fetch Chinese captions (or OCR fallback) and audio.mka into vdir."""
    vdir.mkdir(parents=True, exist_ok=True)
    status_path, audio_path = vdir / "status.json", vdir / "audio.mka"
    if status_path.exists() and (vdir / "cues.json").exists() and audio_path.exists():
        st = load_json(status_path)
        if st.get("state") == "done" and (not force_ocr or st.get("source") == "ocr"):
            return st

    url, t0 = youtube_url(vid), time.time()
    meta = subprocess.run([str(YTDLP), "--print", "%(title)s", "--print", "%(duration)s", url],
                          check=True, capture_output=True, text=True).stdout.strip().splitlines()
    title = meta[0].strip() if meta else vid
    duration = float(meta[1]) if len(meta) > 1 and meta[1] != "NA" else 0.0
    subs_dir, cues, src_kind = vdir / "subs", [], ""

    if not force_ocr:
        download_vtts(vid, subs_dir, ZH_LANGS, check=False)
        best = next((p for lang in ZH_LANGS if (p := subs_dir / f"{vid}.{lang}.vtt").exists() and p.stat().st_size > 100), None)
        if best is not None:
            cues, src_kind = merge_vtt_cues(parse_vtt(best)), f"captions:{best.name}"

    if not cues:
        print(f"== no usable Chinese captions; downloading video for hardsub OCR ({vid})", flush=True)
        video = download_video(
            vid, vdir / "video.mkv",
            fmt="bv*[height<=720][protocol^=m3u8]+ba[protocol^=m3u8]/bv*[height<=720]+ba/b[height<=720]",
            extra_args=("-N", "8"),
        )
        cues = merge_vtt_cues(extract(video, HardsubCjkFormat(crop_y=crop_y), make_ocr(threads)))
        src_kind = "ocr"
        if not audio_path.exists():
            extract_audio(video, audio_path)
        video.unlink(missing_ok=True)
    elif not audio_path.exists():
        print(f"== downloading audio track ({vid})", flush=True)
        download_audio(vid, audio_path, fmt="ba[protocol^=m3u8]/ba", extra_args=("-N", "8"))

    duration = duration or (probe_duration(audio_path) if audio_path.exists() else 0.0)
    write_json(vdir / "cues.json", cues, ensure_ascii=False, indent=1)
    st = {"id": vid, "title": title, "duration": round(duration, 1), "source": src_kind, "cues": len(cues),
          "cues_per_min": round(len(cues) / max(duration, 1.0) * 60, 1),
          "state": "done" if cues else "empty", "seconds": round(time.time() - t0)}
    write_json(status_path, st, ensure_ascii=False, indent=1)
    return st


# ---------------------------------------------------------------- Pass 1: word curation
def count_candidate_words(cues, dic, min_count=2, dict_only=True, min_gap=MIN_OCC_SPACING):
    """Count distinct well-separated occurrences (>= min_gap seconds apart) of multi-char words."""
    counts, last_t, samples = Counter(), {}, {}
    for c in cues:
        h, t = c["hanzi"], c.get("start", 0.0)
        tokens = [y for raw in dic.segment(h)
                  for y in (dic.split_compound(raw) if dict_only and len(raw) >= 2 and not dic.is_dict_word(raw) else [raw])]
        for w in dict.fromkeys(tokens):
            if len(w) < 2 or (dict_only and not dic.is_dict_word(w)) or (w in last_t and abs(t - last_t[w]) < min_gap):
                continue
            last_t[w] = t
            counts[w] += 1
            lst = samples.setdefault(w, [])
            if len(lst) < 3 and h not in lst:
                lst.append(h)
    return [(w, cnt) for w, cnt in counts.most_common() if cnt >= min_count], samples


def build_filter_decision_req(rid, chunk, samples):
    lines = [FILTER_SYSTEM, "", "Candidate tokens:"] + [
        f"#{i} {w} (×{cnt}): {' / '.join(samples.get(w, [])[:2])}" for i, (w, cnt) in enumerate(chunk, 1)
    ]
    criteria = {
        "keep": "Learnable Mandarin vocabulary word or useful compound/term.",
        "name": "Character, surname+title, company/brand, or specific place name.",
        "skip": "Glued fragment, typo/garbage, or ultra-basic pronoun/conjunction/filler.",
    }
    questions = {f"w{i}": {"type": "choice", "instructions": f"Classify token #{i} ({w}).", "criteria": criteria}
                 for i, (w, _) in enumerate(chunk, 1)}
    return llm.DecisionRequest(rid, "\n".join(lines), questions)


def curate_words(vdir, cues, dic, *, top=300, min_count=2, min_hsk=0, dict_only=True,
                 decision_model=DECISION_MODEL, jobs=4, allow_api=True):
    ranked, samples = count_candidate_words(cues, dic, min_count=min_count, dict_only=dict_only)
    pool = ranked[:len(ranked) if top <= 0 else min(len(ranked), max(top * 2 + 120, 800))]
    fpath = pass_path(vdir, "word_filter.json")
    saved = load_json(fpath)
    word_map = saved.get("words", {}) if saved.get("version") == FILTER_VERSION else {}
    todo = [(w, cnt) for w, cnt in pool if w not in word_map]

    if todo and allow_api:
        def on_batch(batches, results):
            for rid, answers in results.items():
                for i, (w, _) in enumerate(batches[rid], 1):
                    ans = answers.get(f"w{i}") or {}
                    if (kind := ans.get("choice")) in ("keep", "name", "skip"):
                        word_map[w] = {"kind": kind, "conf": round(float(ans.get("confidence", 0.0)), 4)}
            write_json(fpath, {"version": FILTER_VERSION, "model": decision_model, "words": word_map},
                       ensure_ascii=False, indent=1, sort_keys=True)
        llm.run_decision_batches(
            todo, DECISION_FILTER_CHUNK, "f", lambda r, ch: build_filter_decision_req(r, ch, samples),
            on_batch, model=decision_model, jobs=jobs, stream=sys.stdout,
            label=f"== pass 1: word curation: {len(todo)} words",
        )

    def kind_of(w):
        v = word_map.get(w)
        return v["kind"] if isinstance(v, dict) else v

    names = {w: "(name)" for w in word_map if kind_of(w) == "name"}
    keep = [(w, cnt) for w, cnt in pool
            if kind_of(w) == "keep" and (min_hsk <= 0 or dic.word_info(w)["level"] >= min_hsk)]
    return (keep[:top] if top > 0 else keep), names


# ---------------------------------------------------------------- Pass 2a & 2b: occurrences & stitching
def _occ_id(word, occ):
    return f"{word}@{cue_key(occ['cues'][occ['indices'].index(occ['center'])])}"


def _fmt_occ_cues(occ, asr, *, space="  ", sep="   heard: "):
    return [
        f"  [{ci}] {c['start']:.1f}-{c['end']:.1f}s{space}{c['hanzi']}"
        + (f"{sep}{h}" if asr and (h := asr.get(cue_key(c), "")) else "")
        + (" *" if occ["indices"][ci] == occ["center"] else "")
        for ci, c in enumerate(occ["cues"])
    ]


def build_occ_grade_req(rid, batch, asr):
    lines, questions = [OCC_GRADE_RUBRIC, "", "Candidate occurrences:"], {}
    for i, (word, occ) in enumerate(batch, 1):
        lines += [f"\n#{i} [target: {word}]", *_fmt_occ_cues(occ, asr, space=" ", sep=" | heard: ")]
        questions[f"o{i}"] = {"type": "noul", "instructions": f"For candidate #{i} (target: {word}): does it form a clean, natural example sentence using {word}?"}
    return llm.DecisionRequest(rid, "\n".join(lines), questions)


def grade_occurrences(vdir, top_words, cues, asr, *, max_examples=DEFAULT_MAX_EXAMPLES,
                      occ_thresh=OCC_THRESH, decision_model=DECISION_MODEL, jobs=4, allow_api=True):
    raw_by_word = {w: find_occurrences(w, cues, asr, max_occs=max_examples + OCC_POOL_EXTRA) for w, _ in top_words}
    gpath = pass_path(vdir, "occ_grade.json")
    saved = load_json(gpath)
    grades = saved.get("grades", {}) if saved.get("version") == OCC_GRADE_VERSION else {}
    todo = [(w, occ) for w, _ in top_words for occ in raw_by_word[w] if _occ_id(w, occ) not in grades]

    if todo and allow_api:
        def on_batch(batches, results):
            for rid, answers in results.items():
                for i, (w, occ) in enumerate(batches[rid], 1):
                    grades[_occ_id(w, occ)] = round(float((answers.get(f"o{i}") or {}).get("noul", 0.0)), 4)
            write_json(gpath, {"version": OCC_GRADE_VERSION, "model": decision_model, "grades": grades},
                       ensure_ascii=False, indent=1, sort_keys=True)
        llm.run_decision_batches(
            todo, DECISION_OCC_CHUNK, "g", lambda r, ch: build_occ_grade_req(r, ch, asr),
            on_batch, model=decision_model, jobs=jobs, stream=sys.stdout,
            label=f"== pass 2a: occurrence prefilter: {len(todo)} occs",
        )

    filtered = {
        w: sorted((occ for occ in raw_by_word[w] if grades.get(_occ_id(w, occ), 1.0) >= occ_thresh),
                  key=lambda o: -grades.get(_occ_id(w, o), 1.0))[:max_examples]
        for w, _ in top_words
    }
    return filtered, grades


def _asr_sim(a, b):
    ca, cb = cjk(a), cjk(b)
    return difflib.SequenceMatcher(None, ca, cb).ratio() if ca and cb else 0.5


def build_window(cues, idx, radius=WINDOW_RADIUS, max_gap=MAX_CUE_GAP):
    lo = hi = idx
    while lo > max(0, idx - radius) and cues[lo]["start"] - cues[lo - 1]["end"] <= max_gap:
        lo -= 1
    while hi < min(len(cues) - 1, idx + radius) and cues[hi + 1]["start"] - cues[hi]["end"] <= max_gap:
        hi += 1
    return list(range(lo, hi + 1))


def find_occurrences(word, cues, asr, max_occs=DEFAULT_MAX_EXAMPLES):
    """Up to `max_occs` diverse, clean occurrence windows containing `word`."""
    hits = sorted(
        (((_asr_sim(c["hanzi"], asr.get(cue_key(c), "")) if asr else 0.8) + (0.15 if 6 <= len(cjk(c["hanzi"])) <= 24 else 0.0),
          idx, build_window(cues, idx))
         for idx, c in enumerate(cues) if word in c["hanzi"]),
        key=lambda x: (-x[0], x[1]),
    )
    chosen = []
    for enforce_gap in (True, False):
        used = {p["center"] for p in chosen}
        for _, idx, win in hits:
            if len(chosen) >= max_occs:
                return chosen
            if idx in used or (enforce_gap and any(abs(cues[idx]["start"] - cues[p["center"]]["start"]) < 5.0 for p in chosen)):
                continue
            chosen.append({"center": idx, "indices": win, "cues": [cues[i] for i in win]})
            used.add(idx)
    return chosen


def pick_prompt(word, count, occs, asr):
    lines = [f"Target word: {word} (appears ×{count} in drama)", ""]
    for oi, occ in enumerate(occs, 1):
        lines += [f"Occurrence {oi}:", *_fmt_occ_cues(occ, asr, space="  ", sep="   heard: "), ""]
    return "\n".join(lines).rstrip()


def validate_one_example(word, occs, ex, asr=None):
    occ_num = ex.get("occ", 0)
    if not (1 <= occ_num <= len(occs)):
        return [f"occ must be 1..{len(occs)}, got {occ_num}."], None
    wcues = occs[occ_num - 1]["cues"]
    sc, ec = ex.get("start_cue", -1), ex.get("end_cue", -1)
    if not (0 <= sc <= ec < len(wcues)):
        return [f"Occurrence {occ_num}: start_cue..end_cue ({sc}..{ec}) out of range 0..{len(wcues) - 1}."], None
    sl = wcues[sc:ec + 1]
    if len(sl) > MAX_CARD_CUES:
        return [f"Occurrence {occ_num}: selected {len(sl)} cues (max {MAX_CARD_CUES})."], None
    if (dur := sl[-1]["end"] - sl[0]["start"]) > MAX_CARD_SECONDS:
        return [f"Occurrence {occ_num}: clip is {dur:.1f}s (max {MAX_CARD_SECONDS}s)."], None

    hanzi, raw_sub, probs = (ex.get("hanzi") or "").strip(), "".join(c["hanzi"] for c in sl), []
    if len(cjk(hanzi)) < MIN_CARD_CJK:
        probs.append(f"Occurrence {occ_num}: hanzi {hanzi!r} is too short (need >= {MIN_CARD_CJK} CJK).")
    if word not in hanzi:
        probs.append(f"Occurrence {occ_num}: hanzi {hanzi!r} must contain target word {word!r}.")
    sim = _asr_sim(hanzi, raw_sub)
    if asr and cjk(raw_asr := "".join(asr.get(cue_key(c), "") for c in sl)):
        sim = max(sim, _asr_sim(hanzi, raw_asr))
    if sim < MIN_FIDELITY:
        probs.append(f"Occurrence {occ_num}: hanzi {hanzi!r} diverges from cues [{sc}..{ec}] ({raw_sub!r}, sim={sim:.2f}).")
    return probs, {
        "occ": occ_num, "start": sl[0]["start"], "end": sl[-1]["end"], "sources": [cue_key(c) for c in sl],
        "raw_hanzi": raw_sub, "hanzi": hanzi, "reason": (ex.get("reason") or "").strip(),
        "typo_fixed": cjk(hanzi) != cjk(raw_sub),
    }


def validate_pick_multi(word, occs, result, asr=None):
    raw_exs = result.get("examples")
    if not isinstance(raw_exs, list):
        return ["Return an 'examples' array (empty if none are usable)."], []
    probs, valid, seen_occ, seen_cjk = [], [], set(), set()
    for ex in raw_exs:
        ep, res = validate_one_example(word, occs, ex, asr=asr)
        if ep or res is None:
            probs.extend(ep)
        elif res["occ"] in seen_occ:
            probs.append(f"Occurrence {res['occ']} returned more than once.")
        elif (k := cjk(res["hanzi"])) not in seen_cjk:
            seen_occ.add(res["occ"])
            seen_cjk.add(k)
            valid.append(res)
    return probs, valid


# ---------------------------------------------------------------- Pass 3: annotation & finalize
def _sent_id(hanzi):
    return "s_" + hashlib.sha1(cjk(hanzi).encode("utf-8")).hexdigest()[:12]


def collect_unique_sentences(top_words, picks, cues, asr, dic, max_examples=DEFAULT_MAX_EXAMPLES, occs_by_word=None):
    by_sid, word_examples = {}, {}
    for word, _ in top_words:
        if not (saved := picks.get(word)):
            word_examples[word] = []
            continue
        occs = occs_by_word[word] if occs_by_word is not None else find_occurrences(word, cues, asr, max_occs=max_examples)
        _, valid = validate_pick_multi(word, occs, saved["raw"], asr=asr)
        word_examples[word] = valid
        for ex in valid:
            sid = _sent_id(ex["hanzi"])
            if sid not in by_sid:
                words_info = [dic.word_info(t) for t in dic.segment(ex["hanzi"])]
                by_sid[sid] = {"id": sid, "hanzi": ex["hanzi"], "pinyin": prefetch_pinyin(ex["hanzi"], dic),
                               "level": sentence_level(words_info)[0], "words": words_info}
    return list(by_sid.values()), word_examples


def resolve_annotations(items, ann_saved, grammar_saved, dic):
    by_sid = index_annotations(ann_saved)
    out = {}
    for src in items:
        found = src["id"] in by_sid
        g, att, err = by_sid.get(src["id"], ({}, 1, None))
        out[src["id"]] = resolve_annotated_card(
            src, g, dic, found=found, allow_blank=(att >= 2),
            grammar_entry=grammar_saved.get(src["id"]), include_exact_level=True,
            extra_fails=((err,) if err else ()),
        )
    return out


def finalize_vocab(vdir, top_words, cues, asr, dic, max_examples=DEFAULT_MAX_EXAMPLES,
                   min_examples=DEFAULT_MIN_EXAMPLES, dict_only=True, occs_by_word=None):
    picks, ann, grammar = (load_json(pass_path(vdir, f)) for f in ("pick.json", "annotate.json", "grammar.json"))
    sent_items, word_examples = collect_unique_sentences(
        top_words, picks, cues, asr, dic, max_examples=max_examples, occs_by_word=occs_by_word)
    annotated = resolve_annotations(sent_items, ann, grammar, dic)

    cards = []
    for rank, (word, count) in enumerate(top_words, 1):
        base = {"rank": rank, "target": word, "count": count, "skip": None, "fail": None, "examples": []}
        if dict_only and not dic.is_dict_word(word):
            cards.append({**base, "skip": "not in dictionary"})
            continue
        if word not in picks:
            cards.append({**base, "fail": "not picked yet"})
            continue
        if not (raw_exs := word_examples.get(word, [])):
            cards.append({**base, "skip": "no clean occurrence"})
            continue

        kept_exs, ex_fails = [], []
        for ex in raw_exs:
            sid = _sent_id(ex["hanzi"])
            if not (a := annotated.get(sid)) or a["fail"]:
                ex_fails.append(a["fail"] if a else "missing annotation")
                continue
            kept_exs.append({
                "id": sid, **{k: ex[k] for k in ("start", "end", "sources", "raw_hanzi", "typo_fixed", "reason")},
                **{k: a[k] for k in ("hanzi", "pinyin", "english", "words", "level", "has_name")},
                **({"grammar": a["grammar"]} if a.get("grammar") else {}),
            })
        if not kept_exs:
            cards.append({**base, "fail": ex_fails[0] if ex_fails else "no annotated examples"})
        elif len(kept_exs) < min_examples:
            cards.append({**base, "skip": f"fewer than {min_examples} distinct examples", "examples": kept_exs})
        else:
            winfo = dic.word_info(word)
            hit = next((x for ex in kept_exs for x in ex["words"] if x["word"] == word and x.get("gloss")), None)
            cards.append({
                **base, "id": f"w{rank:03d}_{word}",
                "target_pinyin": hit["pinyin"] if hit else winfo["pinyin"],
                "target_gloss": hit["gloss"] if hit else winfo["gloss"],
                "target_level": dic.exact_hsk_level(word), "examples": kept_exs,
            })
    write_json(vdir / "cards.json", cards, ensure_ascii=False, indent=1)
    return cards, sent_items, annotated


def build_vocab_package(vdir, cards, slug, title, out_path, speed=1.0, jobs=8):
    return build_word_package(cards, slug=slug, title=title, out_path=out_path,
                              audio_dir=vdir, vid=vdir.name, speed=speed, jobs=jobs)


def write_summary(slug, title, status, cards, names, out_path):
    kept = [c for c in cards if not c.get("skip") and not c.get("fail") and c.get("examples")]
    total_exs = sum(len(c["examples"]) for c in kept)
    rows = [
        ("Target words", len(cards)), ("Kept word cards", len(kept)),
        ("Total example sentences", f"{total_exs} (avg {total_exs / max(len(kept), 1):.1f}/word)"),
        ("Dropped words (no clean occurrence)", sum(bool(c.get("skip")) for c in cards)),
        ("Failed validation", sum(bool(c.get("fail")) for c in cards)),
        ("Subtitle typos fixed", sum(bool(e.get("typo_fixed")) for c in kept for e in c["examples"])),
        ("Grammar notes", sum(bool(e.get("grammar")) for c in kept for e in c["examples"])),
    ]
    md = [
        f"# {title} — Multi-Example Vocab Deck Summary", "",
        f"- Video: `{youtube_url(status.get('id', ''))}` ({format_timestamp(status.get('duration', 0), compact=True)})",
        f"- Source: `{status.get('source', '')}` ({status.get('cues', 0)} cues)",
        f"- Detected drama names ({len(names)}): {', '.join(sorted(names)[:30])}", "",
        "| Metric | Count |", "|---|---|", *(f"| {k} | {v} |" for k, v in rows),
        "", "## Sample top word cards", "", "| # | Word | × | Examples | First example |", "|---|---|---:|---:|---|",
        *(f"| {c['rank']} | {c['target']} | {c['count']} | {len(c['examples'])} | {c['examples'][0]['hanzi']} ({c['examples'][0]['english']}) |" for c in kept[:25]),
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")


def _est_tokens(s):
    n_cjk = len(cjk(s))
    return int(n_cjk * 1.15 + (len(s) - n_cjk) * 0.30)


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="Build top-N multi-example vocab flashcards from a YouTube video/drama")
    ap.add_argument("video", help="YouTube URL or 11-char video ID")
    ap.add_argument("--slug")
    ap.add_argument("--title")
    ap.add_argument("--top", type=int, default=300)
    ap.add_argument("--max-examples", type=int, default=DEFAULT_MAX_EXAMPLES)
    ap.add_argument("--min-examples", type=int, default=DEFAULT_MIN_EXAMPLES)
    ap.add_argument("--allow-non-dict", action="store_true")
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--min-hsk", type=int, default=0)
    ap.add_argument("--ocr", action="store_true")
    ap.add_argument("--ocr-crop", default="0.60,0.96")
    ap.add_argument("--sync", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--decision-model", default=DECISION_MODEL)
    ap.add_argument("--occ-thresh", type=float, default=OCC_THRESH)
    ap.add_argument("--pick-backend", default=HAIKU_BACKEND)
    ap.add_argument("--backend", default=HAIKU_BACKEND)
    ap.add_argument("--grammar-backend", default=SONNET_BACKEND)
    ap.add_argument("--stop-after", choices=("filter", "grade", "pick", "annotate"))
    ap.add_argument("--no-asr", action="store_true")
    ap.add_argument("--no-grammar", action="store_true")
    ap.add_argument("--no-slow", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=DECKS_DIR)
    args = ap.parse_args()

    vid = parse_video_id(args.video)
    vdir = VOCAB_VIDEOS_DIR / vid
    status = fetch_video(vid, vdir, force_ocr=args.ocr, threads=args.threads, crop_y=tuple(map(float, args.ocr_crop.split(","))))
    if status.get("state") != "done":
        sys.exit(f"failed to extract cues for {vid}: {status}")

    cues = load_json(vdir / "cues.json", [])
    title = args.title or status.get("title") or vid
    slug = args.slug or vid
    sync = bool(args.sync or args.limit)
    asr = {} if args.no_asr else transcribe_video(vdir, cues=cues, threads=args.threads, filter_cues=False)
    base_dic, dict_only = Dictionary(), not args.allow_non_dict

    if args.dry_run:
        ranked, samples = count_candidate_words(cues, base_dic, min_count=args.min_count, dict_only=dict_only)
        target_n = len(ranked) if args.top <= 0 else args.top
        pool = ranked[:len(ranked) if args.top <= 0 else min(len(ranked), max(args.top * 2 + 120, 800))]
        n_filter = (len(pool) + DECISION_FILTER_CHUNK - 1) // DECISION_FILTER_CHUNK
        f_tok = sum(_est_tokens(build_filter_decision_req(f"f{i}", pool[i:i + DECISION_FILTER_CHUNK], samples).input)
                    for i in range(0, len(pool), DECISION_FILTER_CHUNK)) + len(pool) * 28
        est_occs, est_sents = target_n * (args.max_examples + OCC_POOL_EXTRA), int(target_n * min(args.max_examples, 2.8))
        print(f"=== DRY RUN (0 API calls) ===\nCues: {len(cues)} | Multi-char words (>={args.min_count}x): {len(ranked)} | Max examples/word: {args.max_examples}")
        print(f"Pass 1 (word filter, {args.decision_model}): {n_filter} call(s), ~{f_tok:,} in tok, 0 out tok")
        print(f"Pass 2a (occ prefilter, {args.decision_model}): ~{(est_occs + DECISION_OCC_CHUNK - 1) // DECISION_OCC_CHUNK} call(s), ~{est_occs*110:,} in tok, 0 out tok")
        print(f"Pass 2b (stitch clean occs, {args.pick_backend}): <= {target_n} calls")
        print(f"Pass 3 (annotate 6/win, {args.backend}): ~{(est_sents + ANNOTATE_WINDOW - 1) // ANNOTATE_WINDOW} calls (~{est_sents} unique sents)")
        if not args.no_grammar:
            print(f"Pass 4 (grammar, {args.grammar_backend}): ~{int(est_sents * 0.22)} calls")
        return

    top_words, names = curate_words(vdir, cues, base_dic, top=args.top, min_count=args.min_count, min_hsk=args.min_hsk,
                                    dict_only=dict_only, decision_model=args.decision_model, jobs=args.jobs, allow_api=not args.build_only)
    top_words, dic = top_words[:args.limit], Dictionary(names=names)
    print(f"== target vocab: {len(top_words)} words, {len(names)} drama names detected", flush=True)
    if args.stop_after == "filter":
        return

    filtered_occs, _ = grade_occurrences(vdir, top_words, cues, asr, max_examples=args.max_examples, occ_thresh=args.occ_thresh,
                                         decision_model=args.decision_model, jobs=args.jobs, allow_api=not args.build_only)
    print(f"== pass 2a summary: {sum(map(bool, filtered_occs.values()))}/{len(top_words)} words "
          f"({sum(map(len, filtered_occs.values()))} occs >= {args.occ_thresh})", flush=True)
    if args.stop_after == "grade":
        return

    if not args.build_only:
        p_backend = llm.resolve_backend(args.pick_backend, sync=sync)
        h_backend = llm.resolve_backend(args.backend, sync=sync)
        ppath = pass_path(vdir, "pick.json")
        picks, occ_cache, reqs, picks_dirty = load_json(ppath), {}, [], False
        for w, cnt in top_words:
            occs = filtered_occs.get(w, [])
            occ_cache[w] = (cnt, occs)
            if not occs:
                if w not in picks:
                    picks[w] = {"version": PICK_VERSION, "attempt": 1, "raw": {"examples": []}}
                    picks_dirty = True
            elif not (s := picks.get(w)) or s.get("version") != PICK_VERSION:
                reqs.append(llm.Request(w, PICK_SYSTEM, pick_prompt(w, cnt, occs, asr), PICK_SCHEMA))
        if picks_dirty:
            write_json(ppath, picks, ensure_ascii=False, indent=1, sort_keys=True)

        def save_picks(results, attempt):
            unclaimed = [w for w in results if w not in occ_cache]
            for w, res in results.items():
                if w in occ_cache:
                    picks[w] = {"version": PICK_VERSION, "attempt": attempt, "raw": res}
            write_json(ppath, picks, ensure_ascii=False, indent=1, sort_keys=True)
            return unclaimed

        def build_pick_reask():
            out = []
            for w, cnt in top_words:
                s, (_, occs) = picks.get(w), occ_cache[w]
                if occs and s and s.get("version") == PICK_VERSION and s.get("attempt", 1) < 2:
                    if probs := validate_pick_multi(w, occs, s["raw"], asr=asr)[0]:
                        out.append(llm.Request(w, PICK_SYSTEM, reask_prompt(
                            pick_prompt(w, cnt, occs, asr), (), s["raw"], probs,
                            closing="Fix all problems (or omit unusable occurrences) and return the corrected JSON."), PICK_SCHEMA))
            return out

        llm.run_with_reask(
            reqs, build_pick_reask, save_picks, p_backend, effort="low", jobs=args.jobs,
            state1=state_path(f"vocab_pick_{slug}.json"), state2=state_path(f"vocab_pick_reask_{slug}.json"),
            label1=f"== pass 2: pick examples ({p_backend}): {len(reqs)} of {len(top_words)} words",
            label2=f"== pass 2 re-ask ({p_backend}): {{}} words",
        )
        sent_items, word_examples = collect_unique_sentences(
            top_words, picks, cues, asr, dic, max_examples=args.max_examples, occs_by_word=filtered_occs)
        print(f"== pass 2 summary: {sum(map(bool, word_examples.values()))}/{len(top_words)} words kept, "
              f"{sum(map(len, word_examples.values()))} examples ({len(sent_items)} unique sentences)", flush=True)
        if args.stop_after == "pick":
            return

        apath = pass_path(vdir, "annotate.json")
        ann_saved = load_json(apath)
        wins = [sent_items[i:i + ANNOTATE_WINDOW] for i in range(0, len(sent_items), ANNOTATE_WINDOW)]
        run_annotate_windows(
            wins, lambda w: format_annotate_window(w, dic, f"Drama: {title}"), ANNOTATE_SYSTEM, apath, ann_saved, dic,
            version=ANNOTATE_VERSION, backend=h_backend, jobs=args.jobs,
            state=state_path(f"vocab_annotate_{slug}.json"), reask_state=state_path(f"vocab_annotate_reask_{slug}.json"),
            label=f"pass 3: annotate sentences ({h_backend}, {len(sent_items)} unique sents)", reask_label=f"pass 3 re-ask ({h_backend})",
        )
        cards, _, annotated = finalize_vocab(vdir, top_words, cues, asr, dic, max_examples=args.max_examples,
                                             min_examples=args.min_examples, dict_only=dict_only, occs_by_word=filtered_occs)
        if args.stop_after == "annotate":
            return
        if not args.no_grammar:
            gpath = pass_path(vdir, "grammar.json")
            gentries = collect_grammar_entries(list(annotated.values()), gpath, use_context=False)
            print(f"== pass 4: grammar notes ({args.grammar_backend}): {len(gentries)} sentences", flush=True)
            run_grammar_pass(
                gentries, llm.resolve_backend(args.grammar_backend, sync=sync),
                effort="low", jobs=args.jobs, state=state_path(f"vocab_grammar_{slug}.json"),
            )

    cards, _, _ = finalize_vocab(vdir, top_words, cues, asr, dic, max_examples=args.max_examples,
                                 min_examples=args.min_examples, dict_only=dict_only, occs_by_word=filtered_occs)
    print(f"== finalized: {sum(not c.get('skip') and not c.get('fail') and bool(c.get('examples')) for c in cards)} kept, "
          f"{sum(bool(c.get('skip')) for c in cards)} dropped, {sum(bool(c.get('fail')) for c in cards)} failed (of {len(cards)})", flush=True)
    build_with_slow(
        lambda path, speed: build_vocab_package(vdir, cards, slug, title, path, speed=speed, jobs=args.jobs),
        args.out_dir / f"{slug}.apkg", include_slow=not args.no_slow and (vdir / "audio.mka").exists(),
    )
    write_summary(slug, title, status, cards, names, REPORTS / f"{slug}_summary.md")


if __name__ == "__main__":
    main()
