#!/usr/bin/env python3
"""Card grading pass using Gemini Decision 2 (v1beta/decisions, 0 output tokens)
-> passes/decision.json.

Replaces Haiku's noisy boolean grading flags (`flag`, `needs_grammar`) with
calibrated probabilities from `gemini-decision-2`:
  - needs_audio_check (video cards): OCR/typo error, hanzi/pinyin/English
    disagreement, doubtful polyphone, or mismatch vs SenseVoice `heard` ASR.
  - needs_grammar: non-obvious construction needing a Sonnet grammar note.
  - is_junk: channel promo/boilerplate (e.g. website/Patreon plug) or garbage.

Packs up to 250 cards per single prefill call (<= 750 questions/call). Works on
video folders (`videos/mc/*`, `videos/peppa/*`) or ebook folders (`--ebook`).

usage:
  decision_grade.py VIDEO_DIR... [--model gemini-decision-2] [--dry-run]
  decision_grade.py --ebook BOOK_DIR... [--dry-run]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402
from dictionary import Dictionary, NON_HSK_LEVELS_PATH  # noqa: E402
from finalize import finalize_video  # noqa: E402
from grammar import known_grammar_text  # noqa: E402
from paths import load_json, pass_path, write_json  # noqa: E402

DEFAULT_MODEL = llm.DECISION_MODEL
DECISION_VERSION = 2
NON_HSK_VERSION = 3
CARDS_PER_CALL = 250  # 3 questions/card = 750 <= 1000 max questions/call
CHECK_CHUNK_SIZE = {1: 500, 2: 350, 3: CARDS_PER_CALL}
WORDS_PER_CALL = 900  # 1 question/word <= 1000 max questions/call
ALL_CHECKS = ("audio", "grammar", "junk")
CHECK_FIELDS = {"audio": "needs_audio_check", "grammar": "needs_grammar", "junk": "is_junk"}

NON_HSK_BAND_LEVEL = {"hsk2": 2, "hsk3": 3, "hsk4": 4, "hsk5": 5, "hsk6": 6, "hsk7-9": 7}
NON_HSK_RUBRIC = """You rate the practical Mandarin learner difficulty of words/compounds that do not appear as standalone entries in the official HSK 3.0 word list.

Choose the lowest HSK 3.0 band where an English-speaking learner should comfortably recognize and understand the word in context:
- "hsk2": Everyday beginner word or completely transparent HSK 1-2 combo (e.g. 这个, 一个, 那个, 不是, 不会, 你好, 每天, 二十, 一次, 不好, 看看, 早上好, 女孩子, 喝酒).
- "hsk3": Lower-intermediate transparent combo or common everyday term (e.g. 买菜, 放暑假, 第一次, 年轻人, 外国人, 有钱, 打伞, 有可能, 长得, 还好).
- "hsk4": Intermediate word/compound appropriate for an HSK 4 learner (e.g. 外地人, 线上, 轮到, 拿来, 试试看, 第一步, 画室, 闻到, 放进).
- "hsk5": Upper-intermediate everyday/modern word or compound accessible at HSK 5 (e.g. 美白, 职场, 外包, 创业者, 性价比, 房贷, 男团, 五官).
- "hsk6": Advanced everyday, formal, or common media/workplace term appropriate for HSK 6 (e.g. 事业单位, 同传, 供应商, 中草药, 二次元, 久远, 书生).
- "hsk7-9": High-level literary, four-char chengyu, rare dialectal/slang, or highly specialized technical term (e.g. 支流, 人生地不熟, 二话不说, 上有老下有小, 血口喷人, 颠倒黑白)."""

AUDIO_THRESH = 0.50
GRAMMAR_THRESH = 0.40
JUNK_THRESH = 0.70

GRAMMAR_RUBRIC_TEMPLATE = """Grammar-note rubric:
Target learner: intermediate English speaker (~3000 Mandarin words) who already knows these patterns when used normally:
{known}.

Answer YES for a card's grammar question if this learner would struggle to map the words onto the sentence's STRUCTURE, even with glosses and an English translation — including any of:
- dropped subject, dropped object, dropped verb of saying, or omitted conditional (如果)
- word order unlike English (fronted topic, topic repeated by a pronoun like 荷兰人…他的, "including X…everything", long modifier before 的/那种)
- a whole clause used as a noun or label
- unclear main predicate
- false starts, scrambled order, or spoken fillers mid-sentence
- classical compression
- a known pattern used in an unusual way

Answer NO if the structure is straightforward for this learner, or if the only notable grammar is a known pattern used normally."""


def grammar_rubric():
    return GRAMMAR_RUBRIC_TEMPLATE.format(known=known_grammar_text())


_Q_AUDIO = (
    "For card #{n}: does this flashcard need an audio check because of a likely OCR/subtitle typo "
    "in hanzi, hanzi/pinyin/English disagreement, doubtful polyphone reading (e.g. 行/得/还), or a "
    "substantive mismatch against `heard` ASR (ignore minor ASR homophones or edge words)?"
)
_Q_GRAMMAR = (
    "For card #{n}: per the grammar-note rubric above, would this intermediate learner struggle to "
    "map the words onto the sentence's STRUCTURE, even with glosses and an English translation?"
)
_Q_JUNK = (
    "For card #{n}: is this card non-learnable channel promo/boilerplate (e.g. website URL, Patreon "
    "or subscribe plug, watermark) or unintelligible garbage that should be skipped from a study deck?"
)


def _format_card(n, c, include_audio=True):
    words = ", ".join(f"{w['word']}={w['gloss']}" for w in c.get("words", []) if w.get("gloss"))
    lines = [
        f"#{n} {c['hanzi']}",
        f"   pinyin: {c.get('pinyin', '')}",
        f"   english: {c.get('english', '')}",
    ]
    if include_audio and c.get("heard"):
        lines.append(f"   heard: {c['heard']}")
    if words:
        lines.append(f"   glosses: {words}")
    return "\n".join(lines)


def normalize_checks(checks=None, *, is_ebook=False, include_audio=None):
    """Resolve and validate requested decision checks -> canonical tuple subset of ALL_CHECKS."""
    if checks is None:
        if include_audio is not None:
            return ALL_CHECKS if include_audio else ("grammar", "junk")
        return ("grammar", "junk") if is_ebook else ALL_CHECKS
    if isinstance(checks, str):
        raw = [s.strip() for s in checks.split(",") if s.strip()]
    else:
        raw = [s.strip() for s in checks if s.strip()]
    bad = [c for c in raw if c not in ALL_CHECKS]
    if bad:
        raise ValueError(f"unknown check(s) {bad!r}; choose from {', '.join(ALL_CHECKS)}")
    if not raw:
        raise ValueError(f"specify at least one check from {', '.join(ALL_CHECKS)}")
    return tuple(c for c in ALL_CHECKS if c in raw)


def build_decision_request(rid, batch, *, checks=None, include_audio=None):
    """Build one DecisionRequest covering a batch of cards for the requested `checks`."""
    active = normalize_checks(checks, include_audio=include_audio)
    header = ((grammar_rubric() + "\n\n") if "grammar" in active else "") + "Evaluate each numbered Mandarin flashcard below.\n\n"
    inp = header + "\n\n".join(_format_card(n, c, include_audio="audio" in active)
                               for n, (_, c) in enumerate(batch, 1))
    questions = {}
    for n, _ in enumerate(batch, 1):
        if "audio" in active:
            questions[f"c{n}_audio"] = {"type": "noul", "instructions": _Q_AUDIO.format(n=n)}
        if "grammar" in active:
            questions[f"c{n}_grammar"] = {"type": "noul", "instructions": _Q_GRAMMAR.format(n=n)}
        if "junk" in active:
            questions[f"c{n}_junk"] = {"type": "noul", "instructions": _Q_JUNK.format(n=n)}
    return llm.DecisionRequest(rid, inp, questions)


def parse_batch_answers(batch, answers, *, checks=None, include_audio=None,
                        audio_thresh=AUDIO_THRESH, grammar_thresh=GRAMMAR_THRESH, junk_thresh=JUNK_THRESH):
    """Convert raw Decisions API `answers` dict -> [(key, grade_record)]."""
    active = normalize_checks(checks, include_audio=include_audio)
    out = []
    for n, (key, c) in enumerate(batch, 1):
        rec = {"version": DECISION_VERSION, "hanzi": c["hanzi"]}
        if "audio" in active:
            a_prob = float((answers.get(f"c{n}_audio") or {}).get("noul", 0.0))
            rec["audio_prob"] = round(a_prob, 4)
            rec["needs_audio_check"] = a_prob >= audio_thresh
        if "grammar" in active:
            g_prob = float((answers.get(f"c{n}_grammar") or {}).get("noul", 0.0))
            rec["grammar_prob"] = round(g_prob, 4)
            rec["needs_grammar"] = g_prob >= grammar_thresh
        if "junk" in active:
            j_prob = float((answers.get(f"c{n}_junk") or {}).get("noul", 0.0))
            rec["junk_prob"] = round(j_prob, 4)
            rec["is_junk"] = j_prob >= junk_thresh
        out.append((key, rec))
    return out


def grade_dirs(dirs, *, checks=None, is_ebook=False, model=DEFAULT_MODEL, jobs=4, redo=False, dry_run=False,
               audio_thresh=AUDIO_THRESH, grammar_thresh=GRAMMAR_THRESH, junk_thresh=JUNK_THRESH):
    active = normalize_checks(checks, is_ebook=is_ebook)
    req_fields = tuple(CHECK_FIELDS[c] for c in active)
    todo, saved_by_dir = [], {}
    for d in map(Path, dirs):
        if not is_ebook and not (d / "cards.json").exists():
            finalize_video(d)
        dpath = pass_path(d, "decision.json")
        saved = load_json(dpath)
        saved_by_dir[d] = (dpath, saved)
        for c in load_json(d / "cards.json", []):
            if c.get("skip") or not c.get("hanzi") or not c.get("english"):
                continue
            prev = saved.get(c["id"])
            has_needed = (
                bool(prev) and prev.get("version") == DECISION_VERSION and prev.get("hanzi") == c["hanzi"]
                and all(f in prev for f in req_fields)
            )
            if redo or not has_needed:
                todo.append(((d, c["id"]), c))

    def on_batch(batches, results):
        touched = set()
        for rid, ans in results.items():
            for (d, cid), rec in parse_batch_answers(
                batches[rid], ans, checks=active,
                audio_thresh=audio_thresh, grammar_thresh=grammar_thresh, junk_thresh=junk_thresh,
            ):
                prev = saved_by_dir[d][1].get(cid)
                if prev and prev.get("hanzi") == rec["hanzi"] and prev.get("version") == DECISION_VERSION:
                    rec = {**prev, **rec}
                saved_by_dir[d][1][cid] = rec
                touched.add(d)
        for d in touched:
            write_json(saved_by_dir[d][0], saved_by_dir[d][1], ensure_ascii=False, indent=1, sort_keys=True)

    llm.run_decision_batches(
        todo, CHECK_CHUNK_SIZE[len(active)], "d",
        lambda rid, b: build_decision_request(rid, b, checks=active),
        on_batch, model=model, jobs=jobs, dry_run=dry_run,
        label=f"{len(todo)} cards across {len(dirs)} dirs (checks={','.join(active)})",
    )


def build_non_hsk_request(rid, batch):
    """Build one Gemini Decision 2 request rating up to WORDS_PER_CALL non-HSK words."""
    lines = [NON_HSK_RUBRIC, "", "Words to rate:"]
    questions = {}
    for i, (w, gloss, sample) in enumerate(batch, 1):
        g_part = f" ({gloss})" if gloss else ""
        s_part = f"  e.g. {sample}" if sample else ""
        lines.append(f"#{i} {w}{g_part}{s_part}")
        questions[f"w{i}"] = {
            "type": "choice",
            "instructions": f"Rate practical difficulty band for word #{i} ({w}).",
            "criteria": {
                "hsk2": "Everyday beginner word or transparent HSK 1-2 combo.",
                "hsk3": "Common lower-intermediate everyday combo/word.",
                "hsk4": "Intermediate word appropriate for HSK 4.",
                "hsk5": "Upper-intermediate everyday/modern word appropriate for HSK 5.",
                "hsk6": "Advanced formal, media, or workplace term appropriate for HSK 6.",
                "hsk7-9": "High-level literary, chengyu, rare slang, or specialized term (HSK 7-9+).",
            },
        }
    return llm.DecisionRequest(rid, "\n".join(lines), questions)


def collect_non_hsk_words(dirs, dic, *, only_low_cards=True):
    """Collect unique non-HSK, non-name words from AI-segmented cards.json files."""
    found = {}
    for d in dirs:
        for c in load_json(Path(d) / "cards.json", []):
            if c.get("skip") or c.get("fail"):
                continue
            if only_low_cards and c.get("level", 99) > 6:
                continue
            for w in c.get("words", []):
                txt = w["word"]
                if w.get("is_name") or txt in dic.hsk or len(txt) < 2:
                    continue
                if txt not in found:
                    found[txt] = (w.get("gloss", ""), c.get("hanzi", ""))
    return found


def grade_non_hsk_words(dirs, *, out_path=NON_HSK_LEVELS_PATH, model=DEFAULT_MODEL, jobs=4,
                        redo=False, dry_run=False, only_low_cards=True):
    """Grade unseen non-HSK words via Gemini Decision 2 -> resources/non_hsk_levels.json."""
    found = collect_non_hsk_words(dirs, Dictionary(), only_low_cards=only_low_cards)
    prev_words = {} if redo else load_json(out_path, {}).get("words", {})
    words_map = {w: v for w, v in prev_words.items() if isinstance(v, dict) and v.get("band") in NON_HSK_BAND_LEVEL}
    todo = [(w, gloss, sample) for w, (gloss, sample) in sorted(found.items()) if w not in words_map]

    def on_batch(batches, results):
        for rid, ans in results.items():
            for i, (w, _, _) in enumerate(batches[rid], 1):
                a = ans.get(f"w{i}") or {}
                if (band := a.get("choice")) in NON_HSK_BAND_LEVEL:
                    words_map[w] = {"band": band, "level": NON_HSK_BAND_LEVEL[band],
                                    "conf": round(float(a.get("confidence", 0.0)), 4)}
        write_json(out_path, {"version": NON_HSK_VERSION, "model": model, "words": words_map},
                   ensure_ascii=False, indent=1, sort_keys=True)

    llm.run_decision_batches(
        todo, WORDS_PER_CALL, "nh", build_non_hsk_request, on_batch,
        model=model, jobs=jobs, dry_run=dry_run,
        label=f"{len(todo)} unseen non-HSK words (of {len(found)} found)",
    )
    return words_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--ebook", action="store_true", help="grade ebook folders (books/<slug>)")
    ap.add_argument("--checks",
                    help="comma-separated checks to run from audio,grammar,junk (default: all, or grammar,junk for --ebook)")
    ap.add_argument("--non-hsk", action="store_true",
                    help="grade unique non-HSK words from cards.json -> resources/non_hsk_levels.json")
    ap.add_argument("--all-cards", action="store_true",
                    help="with --non-hsk, include non-HSK words from HSK7-9 cards too")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--audio-thresh", type=float, default=AUDIO_THRESH)
    ap.add_argument("--grammar-thresh", type=float, default=GRAMMAR_THRESH)
    ap.add_argument("--junk-thresh", type=float, default=JUNK_THRESH)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.non_hsk:
        grade_non_hsk_words(
            args.dirs, model=args.model, jobs=args.jobs, redo=args.redo,
            dry_run=args.dry_run, only_low_cards=not args.all_cards,
        )
        return
    grade_dirs(
        args.dirs, checks=args.checks, is_ebook=args.ebook, model=args.model, jobs=args.jobs,
        redo=args.redo, dry_run=args.dry_run,
        audio_thresh=args.audio_thresh, grammar_thresh=args.grammar_thresh, junk_thresh=args.junk_thresh,
    )


if __name__ == "__main__":
    main()
