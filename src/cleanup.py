#!/usr/bin/env python3
"""Unified text pass (Claude Haiku 5.5, Message Batches): restructures raw
subtitle cards into study-sized sentences, writes card pinyin and English,
selects CC-CEDICT entries/glosses, marks cards needing grammar notes, and
flags text/audio issues for audio_check.py.

Works directly on classified.json + passes/asr.json (no separate v1 review pass).
Saves raw answers to passes/cleanup.json; finalize.py deterministically builds
specs and cards.json from them.

usage:
  cleanup.py VIDEO_DIR... --sample N [--backend B]   N random windows now, printed
  cleanup.py VIDEO_DIR... [--backend B]              all pending windows
  cleanup.py VIDEO_DIR... --keys FILE                only windows listed in JSON {vid: [keys]}
  cleanup.py VIDEO_DIR... --redo                     resend windows already done
"""
import argparse
import json
import random
import sys
from pathlib import Path

import llm
from cards import FLAG_FIELDS, pick_problems, windows
from dictionary import dict_for, level_name
from paths import CJK_RE, DECKS, cue_key, deck_of, load_json, pass_path, state_path, write_json
from pinyin import BREVE_TO_CARON

PROMPT_VERSION = 4  # 4: unified pipeline (Haiku writes pinyin, 40-char guide, no '|', 1-2 glosses, OCR flagging)
DEFAULT_BACKEND = "claude-batch:claude-haiku-5-5"
CONTEXT = 2

SOURCE_TEXT = {
    "mc": "the burned-in subtitles of Mandarin Corner videos (unscripted conversations and interviews; "
          "the hanzi, pinyin and English lines were OCR'd separately)",
    "captions": "the typed captions of Peppa Pig dubbed in Mandarin (a cartoon; short scripted lines)",
}

SYSTEM = """You turn raw Mandarin subtitle cues from {source} into clean sentence flashcards. Each card plays its clip and shows hanzi, pinyin, English, and a word-by-word dictionary breakdown. "heard" is what a speech recognizer heard in the clip (it writes homophones, digits and wrong names, drops fillers, and may catch words of neighbouring lines). "ocr_pinyin" (when given) is the subtitler's pinyin line read independently.

You get a window of consecutive numbered cues, between a few context lines. Return the final cards for the numbered cues, in order.

Cards (hanzi):
- Each card should hold one complete, study-sized sentence. Join consecutive cues that are parts of one sentence (a clause cut off mid-way, an object or complement on the next cue).
- End a card where a sentence ends, and split at clause openers like 所以 and 但是 when both parts stand on their own. Use about 40 characters as a guide, going longer only when the sentence truly can't be split.
- Never join two speakers' turns: keep a question and its answer apart, and keep a short reply (对, 是的, 可以啊, 嗯嗯, 好的) on its own card or with its own speaker. Never leave "|" (a speaker-turn separator) in hanzi or english.
- Cut a cue in two only when each part is a complete sentence on its own (at least 4 characters).
- A final card's hanzi must be the exact characters of its source cues in order: never change, add, or drop a character (flag OCR/typo errors instead so audio_check verifies them by ear).

pinyin: the card's pinyin line for this hanzi, spaced by word, with proper neutral tones (shíhou, dōngxi, bàba), capitalised names, 一/不 tone sandhi, and numbers read as spoken (40% -> bǎifēnzhī sìshí). Must match every character of hanzi and agree with your chosen dictionary entries.

english: a natural translation of exactly this card's hanzi, nothing from context lines and nothing missing. Keep the subtitler's English when it already does that; rewrite it when it carries words of a neighbouring card, misses part of the card, is missing, or is a watermark.

words: the card's Chinese words in order, spelling its Chinese characters exactly. Keep the given split where convincing and re-segment where not: split glued non-dictionary phrases (几张 -> 几 + 张) and compounds whose dictionary sense doesn't fit here (有用 in 有用一些精华 -> 有 + 用; 天才 in 天才刚亮 -> 天 + 才). Use entry "NAME" for a person, brand, place, or slang name the dictionary lacks (e.g. 油管 for YouTube, 吴亦凡). Otherwise pick the dictionary entry letter matching this sentence's reading and meaning, and ONLY the 1-2 gloss numbers that fit this card (never dump long sense lists like 的). Use entry "" when the word isn't in the dictionary.

needs_grammar: true when a learner at the card's level couldn't work out how the sentence means what the English says from the words' glosses alone (本来就, emphatic 是, 地 before a verb, 去 before a verb, 把/被, result/potential complements, 是…的, 连…都, 不是…吗, 哪个…都). A question particle, plain 了, or softening particle alone is not enough. grammar_focus: those constructions in a few words, else "".

flag: one short sentence when the card doesn't hang together, so someone listens to the clip: an OCR error or typo in hanzi (look-alike, dropped or stray character, using ocr_pinyin and heard as evidence), hanzi/pinyin/English disagree, a reading is doubtful (行 xíng/háng, 得 de/děi, 还 hái/huán), or "heard" suggests words of this card are missing or the clip holds different speech. Else "". Recognizer slips alone or edge words from neighbouring lines are not reasons to flag. flag_fields: which of hanzi, pinyin, english, words, boundary are in doubt."""

SCHEMA = {
    "type": "object",
    "properties": {"cards": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "hanzi": {"type": "string"},
            "pinyin": {"type": "string"},
            "english": {"type": "string"},
            "words": {"type": "array", "items": {
                "type": "object",
                "properties": {
                    "w": {"type": "string"},
                    "entry": {"type": "string"},
                    "glosses": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["w", "entry", "glosses"],
                "additionalProperties": False,
            }},
            "needs_grammar": {"type": "boolean"},
            "grammar_focus": {"type": "string"},
            "flag": {"type": "string"},
            "flag_fields": {"type": "array", "items": {"type": "string", "enum": FLAG_FIELDS}},
        },
        "required": ["hanzi", "pinyin", "english", "words", "needs_grammar", "grammar_focus",
                     "flag", "flag_fields"],
        "additionalProperties": False,
    }}},
    "required": ["cards"],
    "additionalProperties": False,
}


def system_for(vdir):
    kind = "captions" if DECKS[deck_of(vdir)]["captions"] else "mc"
    return SYSTEM.format(source=SOURCE_TEXT[kind])


class Video:
    """A video's source cards (classified.json) and saved cleanup.json answers."""

    def __init__(self, vdir):
        self.dir = Path(vdir)
        self.dic = dict_for(self.dir)
        self.system = system_for(self.dir)
        self.cards = [c for c in load_json(self.dir / "classified.json", []) if not c["skip"]]
        self.asr = load_json(pass_path(self.dir, "asr.json"))
        self.path = pass_path(self.dir, "cleanup.json")
        self.saved = load_json(self.path)
        self.windows = windows(self.cards)

    def pending(self, redo=False):
        out = []
        for w in self.windows:
            s = self.saved.get(cue_key(w[0]))
            if (redo or not s or s.get("keys") != [cue_key(c) for c in w]
                    or s.get("version") != PROMPT_VERSION):
                out.append(w)
        return out

    def neighbours(self, w):
        i = self.cards.index(w[0])
        j = i + len(w)
        return self.cards[max(0, i - CONTEXT):i], self.cards[j:j + CONTEXT]


def prompt_words(w, dic):
    """Words whose dictionary entries are listed in the first prompt (including glued subwords)."""
    words = [x["word"] for c in w for x in c["words"]]
    words += [y for x in words for y in dic.glued(x)]
    return list(dict.fromkeys(words))


def prompt(video, w):
    before, after = video.neighbours(w)
    lines = ["Before:"] + [f"  {c['hanzi']}  ({c.get('english', '')})" for c in before] + [""]
    for i, c in enumerate(w, 1):
        heard = video.asr.get(cue_key(c), "")
        ws = [x["word"] for x in c["words"]]
        ocr_py = c.get("pinyin_ocr", "").translate(BREVE_TO_CARON).strip()
        lines += [f"#{i} {c['hanzi']}"]
        if ocr_py:
            lines.append(f"   ocr_pinyin: {ocr_py}")
        lines += [
            f"   english: {c.get('english', '') or '(missing)'}",
            f"   heard: {heard}",
            f"   level: {level_name(c['level'])}   words: {' '.join(ws)}",
        ]
    lines += ["", "After:"] + [f"  {c['hanzi']}" for c in after]
    lines += ["", "Dictionary:"] + [video.dic.describe(x) for x in prompt_words(w, video.dic)]
    return "\n".join(lines)


def reask_prompt(first_prompt, w, answer, problems, dic):
    """First prompt + previous answer + problem list + dictionary entries for any
    newly segmented words not already shown in the first prompt."""
    shown = set(prompt_words(w, dic))
    ans = [x["w"] for g in answer.get("cards") or [] for x in g.get("words", []) if CJK_RE.search(x["w"])]
    new = [y for x in ans for y in ([x] if dic.candidates(x) else dic.glued(x)) if y not in shown]
    extra = (["", "Dictionary, words of your split:"] + [dic.describe(x) for x in dict.fromkeys(new)]
             if new else [])
    return "\n".join([
        first_prompt, "",
        "Your previous answer:", json.dumps(answer, ensure_ascii=False), "",
        "It has these problems:", *[f"- {x}" for x in problems], *extra, "",
        "Answer again for the whole window, fixing them.",
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dirs", type=Path, nargs="+")
    ap.add_argument("--backend", default=DEFAULT_BACKEND)
    ap.add_argument("--effort", default="low", help="reasoning effort (low|medium|high)")
    ap.add_argument("--sample", type=int, help="N random windows, synchronously, printed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--redo", action="store_true", help="resend windows already done")
    ap.add_argument("--dry-run", action="store_true", help="print prompts only")
    ap.add_argument("--no-reask", action="store_true", help="skip re-asking windows with problems")
    ap.add_argument("--out", type=Path, help="with --sample: write results here instead of videos")
    ap.add_argument("--keys", type=Path, help="JSON {video: [source start keys]}: only those windows")
    args = ap.parse_args()

    videos = {v.name: Video(v) for v in args.video_dirs}
    wins = {f"{name}|{cue_key(w[0])}": w for name, v in videos.items() for w in v.windows}
    if args.keys:
        only = load_json(args.keys)
        wins = {rid: w for rid, w in wins.items()
                if {cue_key(c) for c in w} <= set(only.get(rid.split("|")[0], ()))}

    reqs = []
    for name, v in videos.items():
        for w in v.pending(args.redo):
            rid = f"{name}|{cue_key(w[0])}"
            if rid in wins:
                reqs.append(llm.Request(rid, v.system, prompt(v, w), SCHEMA))

    n_windows = sum(len(v.windows) for v in videos.values())
    print(f"{len(reqs)} of {n_windows} windows to send", file=sys.stderr)
    if args.sample:
        reqs = random.Random(args.seed).sample(reqs, min(args.sample, len(reqs)))
    sampled_ids = {r.id for r in reqs} if args.sample else None

    if args.dry_run:
        for s in dict.fromkeys(v.system for v in videos.values()):
            print(s)
        for r in reqs:
            print(f"--- {r.id}\n{r.user}")
        return

    sample_out = {}
    attempt = [1]

    def save(results):
        touched = set()
        for rid, res in results.items():
            name, wid = rid.split("|")
            if rid not in wins:
                print(f"  skipped result for {rid}: no such window now", flush=True)
                continue
            v, w = videos[name], wins[rid]
            entry = {
                "keys": [cue_key(c) for c in w],
                "version": PROMPT_VERSION,
                "attempt": attempt[0],
                "model": args.backend,
                "raw": res,
            }
            if args.out:
                sample_out[rid] = entry
            else:
                v.saved[wid] = entry
                touched.add(name)
        for name in touched:
            write_json(videos[name].path, videos[name].saved,
                       ensure_ascii=False, indent=1, sort_keys=True)
        if args.out:
            write_json(args.out, sample_out, ensure_ascii=False, indent=1, sort_keys=True)

    backend = llm.sync_backend(args.backend) if (args.sample or args.keys) else args.backend
    usage = llm.run(reqs, backend, save, effort=args.effort, jobs=args.jobs,
                    verbose=bool(args.sample), state=state_path("cleanup_batch.json"))

    if not args.no_reask:
        reask_reqs = []
        target_ids = sampled_ids if args.out else wins
        for rid in target_ids:
            w = wins[rid]
            name, wid = rid.split("|")
            v = videos[name]
            saved = sample_out.get(rid) if args.out else v.saved.get(wid)
            if (not saved or saved.get("keys") != [cue_key(c) for c in w]
                    or saved.get("version") != PROMPT_VERSION or saved.get("attempt", 1) >= 2):
                continue
            probs = pick_problems(w, saved["raw"], v.dic)
            if probs:
                reask_reqs.append(llm.Request(
                    rid, v.system, reask_prompt(prompt(v, w), w, saved["raw"], probs, v.dic), SCHEMA))
        print(f"{len(reask_reqs)} windows to ask again", file=sys.stderr)
        if reask_reqs:
            attempt[0] = 2
            llm.run(reask_reqs, backend, save, effort=args.effort, jobs=args.jobs,
                    verbose=bool(args.sample), state=state_path("cleanup_reask.json"))
            attempt[0] = 1

    if args.sample and usage.calls:
        print(f"per window: {usage.input / usage.calls:.0f} in, "
              f"{usage.output / usage.calls:.0f} out; {n_windows} windows in these videos")


if __name__ == "__main__":
    main()
