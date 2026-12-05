#!/usr/bin/env python3
"""Listen to the flagged cards with Gemini and correct them:
videos/<id>/audio_check.json ({"<card id>": result}).

Only cards with flags (finalize.py: the text pass's reason, a reading that
differs from the chosen dictionary entry, a transcript that doesn't cover the
card, an estimated cut time) are sent, one card per request with its clip
(cut from the local audio.mka with build_deck's padding; a joined card is one
continuous cut). The model hears the clip and returns the card as it should
be: hanzi, pinyin, English, the dictionary entries, and whether the clip holds
the card. finalize.py applies the result with the first review's guards (no
homophone-only swaps, pinyin must fit the hanzi, no fix that agrees less with
the on-screen pinyin).

usage:
  audio_check.py VIDEO_DIR... --sample N   N random flagged cards now, printed
  audio_check.py VIDEO_DIR...              all flagged cards not checked yet
"""
import argparse
import json
import random
import sys
from pathlib import Path

import llm
from build_deck import slice_audio
from finalize import Finalizer
from classify import load_names
from paths import pass_path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BACKEND = "gemini:gemini-3.8-flash"
LETTERS = "ABCDEF"

SYSTEM = """You check one Mandarin flashcard against its audio clip. The clip was cut around the card's subtitle, so it may start or end with a word or two of the neighbouring lines: those are not part of the card.

Listen, then return the card as it should be:
- hanzi: the subtitle line, corrected only where the clip clearly says something else (a wrong or missing character). Keep the subtitler's wording, fillers left out, and punctuation. Characters that sound the same (他/她/它, 的/地/得, 在/再) can't be told apart by ear: keep them unless the sentence makes them wrong.
- pinyin: the card pinyin, with readings and tones as spoken in the clip (polyphones like 行 xíng/háng, 得 de/děi, 还 hái/huán, neutral tones), in the same format.
- english: a natural translation of exactly the corrected hanzi.
- words: the words of the corrected hanzi in order, each with the letter of the dictionary entry it uses here and 1-2 gloss numbers of that entry ("" when not listed).
- audio: match (the clip holds the whole card) | partial (part of the card is missing from the clip) | mismatch (the clip holds other speech).
- reason: one short sentence on what you changed, or "ok"."""

SCHEMA = {
    "type": "object",
    "properties": {
        "hanzi": {"type": "string"},
        "pinyin": {"type": "string"},
        "english": {"type": "string"},
        "words": {"type": "array", "items": {
            "type": "object",
            "properties": {"w": {"type": "string"}, "entry": {"type": "string"},
                           "glosses": {"type": "array", "items": {"type": "integer"}}},
            "required": ["w", "entry", "glosses"], "additionalProperties": False}},
        "audio": {"type": "string", "enum": ["match", "partial", "mismatch"]},
        "reason": {"type": "string"},
    },
    "required": ["hanzi", "pinyin", "english", "words", "audio", "reason"],
    "additionalProperties": False,
}


def prompt(card, before, after, dic):
    words = " ".join(f"{w['word']}[{LETTERS[w['entry']] if w.get('entry', -1) >= 0 else ''}]"
                     for w in card["words"])
    lines = [f"Line before: {before}", f"Line after: {after}", "",
             f"hanzi: {card['hanzi']}", f"pinyin: {card['pinyin']}", f"english: {card['english']}",
             f"words (entry chosen): {words}",
             "Why it was flagged: " + "; ".join(card["flags"].values())]
    if card.get("clip"):
        lines.append(f"(an earlier check called the clip {card['clip']})")
    lines += ["", "Dictionary:"] + [dic.describe(w) for w in dict.fromkeys(x["word"] for x in card["words"])]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dirs", type=Path, nargs="+")
    ap.add_argument("--backend", default=DEFAULT_BACKEND)
    ap.add_argument("--thinking", default="low")
    ap.add_argument("--sample", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--names", type=Path)
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()

    fin = Finalizer(load_names(args.names) if args.names else None)
    reqs, info = [], {}
    for vdir in args.video_dirs:
        path = pass_path(vdir, "audio_check.json")
        done = json.loads(path.read_text()) if path.exists() else {}
        cards = fin.video(vdir)
        for i, c in enumerate(cards):
            if not c["flags"] or c["skip"]:
                continue
            old = done.get(c["id"])
            if old and old.get("input_hanzi") == c.get("hanzi_ocr", c["hanzi"]) and not args.redo:
                continue
            reqs.append((vdir, i, c, cards))
    print(f"{len(reqs)} flagged cards to check", file=sys.stderr)
    if args.sample:
        reqs = random.Random(args.seed).sample(reqs, min(args.sample, len(reqs)))

    requests_ = []
    for vdir, i, c, cards in reqs:
        clip = vdir / "clips" / "check" / f"{vdir.name}_{c['id'].replace(':', '_').replace('+', 'p')}.mp3"
        slice_audio(vdir / "audio.mka", c["start"], c["end"], clip)
        before = cards[i - 1]["hanzi"] if i else ""
        after = cards[i + 1]["hanzi"] if i + 1 < len(cards) else ""
        rid = f"{vdir.name}|{c['id']}"
        info[rid] = (vdir, c)
        requests_.append(llm.Request(rid, SYSTEM, prompt(c, before, after, fin.dic), SCHEMA,
                                     audio=[("audio/mp3", clip.read_bytes())]))

    def save(results):
        by_video = {}
        for rid, v in results.items():
            vdir, c = info[rid]
            v["words"] = [[w["w"], *fin.dic.parse_choice(w["entry"], w["glosses"])] for w in v["words"]]
            v["input_hanzi"] = c.get("hanzi_ocr", c["hanzi"])
            v["flags"] = c["flags"]
            by_video.setdefault(vdir, {})[c["id"]] = v
        for vdir, vs in by_video.items():
            path = pass_path(vdir, "audio_check.json")
            old = json.loads(path.read_text()) if path.exists() else {}
            llm.write_json(path, old | vs, ensure_ascii=False, indent=1, sort_keys=True)

    llm.run(requests_, args.backend, save, effort=args.thinking, jobs=args.jobs, verbose=bool(args.sample))


if __name__ == "__main__":
    main()
