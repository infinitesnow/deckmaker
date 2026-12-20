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
from dictionary import Dictionary, NON_HSK_LEVELS_PATH, level_name  # noqa: E402
from finalize import finalize_video  # noqa: E402
from paths import load_json, pass_path, write_json  # noqa: E402

DEFAULT_MODEL = "gemini-decision-2"
DECISION_VERSION = 1
NON_HSK_VERSION = 3
CARDS_PER_CALL = 250  # 3 questions/card = 750 <= 1000 max questions/call
WORDS_PER_CALL = 900  # 1 question/word <= 1000 max questions/call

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
GRAMMAR_THRESH = 0.60
JUNK_THRESH = 0.70

_Q_AUDIO = (
    "For card #{n}: does this flashcard need an audio check because of a likely OCR/subtitle typo "
    "in hanzi, hanzi/pinyin/English disagreement, doubtful polyphone reading (e.g. 行/得/还), or a "
    "substantive mismatch against `heard` ASR (ignore minor ASR homophones or edge words)?"
)
_Q_GRAMMAR = (
    "For card #{n}: would an English-speaking learner at this card's HSK level need a short grammar "
    "note beyond the word glosses to understand a key construction (e.g. 本来就, 把/被, 是…的, 连…都, "
    "越…越, result/potential complements, emphatic 是, 倒/却)? Plain 了 or question particles alone are NO."
)
_Q_JUNK = (
    "For card #{n}: is this card non-learnable channel promo/boilerplate (e.g. website URL, Patreon "
    "or subscribe plug, watermark) or unintelligible garbage that should be skipped from a study deck?"
)


def _format_card(n, c, include_audio=True):
    words = ", ".join(f"{w['word']}={w['gloss']}" for w in c.get("words", []) if w.get("gloss"))
    lines = [
        f"#{n} [{level_name(c.get('level', 4))}] {c['hanzi']}",
        f"   pinyin: {c.get('pinyin', '')}",
        f"   english: {c.get('english', '')}",
    ]
    if include_audio and c.get("heard"):
        lines.append(f"   heard: {c['heard']}")
    if words:
        lines.append(f"   glosses: {words}")
    return "\n".join(lines)


def build_decision_request(rid, batch, *, include_audio=True):
    """Build one DecisionRequest covering up to CARDS_PER_CALL cards."""
    header = "Evaluate each numbered Mandarin flashcard below.\n\n"
    inp = header + "\n\n".join(_format_card(n, c, include_audio=include_audio)
                               for n, (_, c) in enumerate(batch, 1))
    questions = {}
    for n, _ in enumerate(batch, 1):
        if include_audio:
            questions[f"c{n}_audio"] = {"type": "noul", "instructions": _Q_AUDIO.format(n=n)}
        questions[f"c{n}_grammar"] = {"type": "noul", "instructions": _Q_GRAMMAR.format(n=n)}
        questions[f"c{n}_junk"] = {"type": "noul", "instructions": _Q_JUNK.format(n=n)}
    return llm.DecisionRequest(rid, inp, questions)


def parse_batch_answers(batch, answers, *, include_audio=True,
                        audio_thresh=AUDIO_THRESH, grammar_thresh=GRAMMAR_THRESH, junk_thresh=JUNK_THRESH):
    """Convert raw Decisions API `answers` dict -> [(key, grade_record)]."""
    out = []
    for n, (key, c) in enumerate(batch, 1):
        g_prob = float((answers.get(f"c{n}_grammar") or {}).get("noul", 0.0))
        j_prob = float((answers.get(f"c{n}_junk") or {}).get("noul", 0.0))
        rec = {
            "version": DECISION_VERSION,
            "hanzi": c["hanzi"],
            "grammar_prob": round(g_prob, 4),
            "junk_prob": round(j_prob, 4),
            "needs_grammar": g_prob >= grammar_thresh,
            "is_junk": j_prob >= junk_thresh,
        }
        if include_audio:
            a_prob = float((answers.get(f"c{n}_audio") or {}).get("noul", 0.0))
            rec["audio_prob"] = round(a_prob, 4)
            rec["needs_audio_check"] = a_prob >= audio_thresh
        out.append((key, rec))
    return out


def grade_dirs(dirs, *, is_ebook=False, model=DEFAULT_MODEL, jobs=4, redo=False, dry_run=False,
               audio_thresh=AUDIO_THRESH, grammar_thresh=GRAMMAR_THRESH, junk_thresh=JUNK_THRESH):
    todo = []  # [((dpath, cid), card)]
    saved_by_dir = {}

    for d in dirs:
        d = Path(d)
        cards_path = d / "cards.json"
        if not is_ebook and not cards_path.exists():
            finalize_video(d)
        cards = load_json(cards_path, [])
        dpath = (d / "passes" / "decision.json") if is_ebook else pass_path(d, "decision.json")
        saved = load_json(dpath)
        saved_by_dir[d] = (dpath, saved)
        for c in cards:
            if c.get("skip"):
                continue
            # Only grade cards that have hanzi/english (ignore uncleaned/hard-failed text cards)
            if not c.get("hanzi") or not c.get("english"):
                continue
            cid = c["id"]
            prev = saved.get(cid)
            if (not redo and prev and prev.get("version") == DECISION_VERSION
                    and prev.get("hanzi") == c["hanzi"]):
                continue
            todo.append(((d, cid), c))

    reqs, batches = [], {}
    include_audio = not is_ebook
    for i in range(0, len(todo), CARDS_PER_CALL):
        batch = todo[i:i + CARDS_PER_CALL]
        rid = f"d{i}"
        batches[rid] = batch
        reqs.append(build_decision_request(rid, batch, include_audio=include_audio))

    print(f"{len(todo)} cards across {len(dirs)} dirs -> {len(reqs)} decision calls ({model})", file=sys.stderr)
    if dry_run:
        if reqs:
            print(f"--- {reqs[0].id} ({len(reqs[0].questions)} questions)\n{reqs[0].input[:2500]}")
        return

    def save(results):
        touched = set()
        for rid, ans in results.items():
            for (d, cid), rec in parse_batch_answers(
                batches[rid], ans, include_audio=include_audio,
                audio_thresh=audio_thresh, grammar_thresh=grammar_thresh, junk_thresh=junk_thresh,
            ):
                saved_by_dir[d][1][cid] = rec
                touched.add(d)
        for d in touched:
            dpath, saved = saved_by_dir[d]
            write_json(dpath, saved, ensure_ascii=False, indent=1, sort_keys=True)

    llm.run_decisions(reqs, save, model=model, jobs=jobs)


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
    dic = Dictionary()
    found = collect_non_hsk_words(dirs, dic, only_low_cards=only_low_cards)
    saved = load_json(out_path, {})
    prev_words = saved.get("words", {}) if not redo else {}
    # Reuse already-graded hsk2/hsk3/hsk4/hsk5/hsk6-9 entries; re-grade legacy "hsk5+" entries
    words_map = {w: v for w, v in prev_words.items()
                 if isinstance(v, dict) and v.get("band") in NON_HSK_BAND_LEVEL}

    todo = [(w, gloss, sample) for w, (gloss, sample) in sorted(found.items()) if w not in words_map]
    reqs, batches = [], {}
    for i in range(0, len(todo), WORDS_PER_CALL):
        batch = todo[i:i + WORDS_PER_CALL]
        rid = f"nh{i}"
        batches[rid] = batch
        reqs.append(build_non_hsk_request(rid, batch))

    print(f"{len(todo)} unseen non-HSK words (of {len(found)} found) -> {len(reqs)} decision call(s) ({model})",
          file=sys.stderr)
    if dry_run:
        if reqs:
            print(f"--- {reqs[0].id} ({len(reqs[0].questions)} questions)\n{reqs[0].input[:2500]}")
        return words_map

    def save(results):
        for rid, ans in results.items():
            for i, (w, _, _) in enumerate(batches[rid], 1):
                a = ans.get(f"w{i}") or {}
                band = a.get("choice")
                if band in NON_HSK_BAND_LEVEL:
                    words_map[w] = {
                        "band": band,
                        "level": NON_HSK_BAND_LEVEL[band],
                        "conf": round(float(a.get("confidence", 0.0)), 4),
                    }
        write_json(out_path, {"version": NON_HSK_VERSION, "model": model, "words": words_map},
                   ensure_ascii=False, indent=1, sort_keys=True)

    llm.run_decisions(reqs, save, model=model, jobs=jobs)
    return words_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument("--ebook", action="store_true", help="grade ebook folders (books/<slug>)")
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
        args.dirs, is_ebook=args.ebook, model=args.model, jobs=args.jobs,
        redo=args.redo, dry_run=args.dry_run,
        audio_thresh=args.audio_thresh, grammar_thresh=args.grammar_thresh, junk_thresh=args.junk_thresh,
    )


if __name__ == "__main__":
    main()
