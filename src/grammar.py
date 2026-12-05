#!/usr/bin/env python3
"""Grammar notes for the cards the text pass marked (needs_grammar), written
by Claude Sonnet: passes/grammar.json ({"<card id>": {"hanzi", "note"}}).
Shown on the card below the word breakdown. A note is kept only while the
card's hanzi is the one it was written for.

usage:
  grammar.py VIDEO_DIR... --sample N   N random cards now, printed
  grammar.py VIDEO_DIR...              every marked card without a note (Message Batches)
"""
import argparse
import json
import random
import sys
from pathlib import Path

import llm
from classify import load_names
from finalize import Finalizer
from paths import pass_path, state_path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BACKEND = "claude-batch:claude-sonnet-5-5"  # chosen 2026-12-05 over Opus, Kimi, Gemini

SYSTEM = """You write the grammar note of a Mandarin sentence flashcard for an English-speaking learner. The card already shows the hanzi, pinyin, an English translation and a word-by-word dictionary breakdown; the note explains what those don't: how the constructions in focus make the sentence mean what it means.

Format, plain text:
- First line: the meaning of the whole sentence in quotes, adjusted from the given English only if it misses a nuance the note explains.
- Then one line per construction: "X = explanation." Say what it does here, in a sentence or two, with an English parallel where one helps. Mention a common misreading when there is one (是 that is emphatic rather than "to be", 去 before a verb that isn't physical going).
- Only what this sentence needs: 2-5 lines after the first, no headings, no pinyin for words the breakdown already has, no general lessons.

Example
Sentence: 但是我本来就是很喜欢独立地去学
Note:
"But I've always liked learning independently anyway."
本来就 = "originally / by nature / already to begin with": this was true before and regardless of anything else. Here it's "I've always been like this."
是 is emphatic, not "to be": it stresses the statement, like "I do like…".
独立地 = independently. 地 (de) turns an adjective into an adverb before a verb, like English "-ly".
去学 = "go about learning". 去 before a verb often isn't physical going: it marks taking an action, roughly "go and"."""

SCHEMA = {"type": "object", "properties": {"note": {"type": "string"}},
          "required": ["note"], "additionalProperties": False}


def prompt(card, before, after):
    words = "\n".join(f"  {w['word']} {w['pinyin']}: {w['gloss']}" for w in card["words"])
    return (f"Line before: {before}\nLine after: {after}\n\n"
            f"Sentence: {card['hanzi']}\nPinyin: {card['pinyin']}\nEnglish: {card['english']}\n"
            f"Breakdown:\n{words}\nIn focus: {card['grammar_focus'] or '(the sentence’s constructions)'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dirs", type=Path, nargs="+")
    ap.add_argument("--backend", default=DEFAULT_BACKEND)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--sample", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--names", type=Path)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, help="write results here (JSON) instead of grammar.json")
    args = ap.parse_args()

    fin = Finalizer(load_names(args.names) if args.names else None)
    reqs, info = [], {}
    for vdir in args.video_dirs:
        path = pass_path(vdir, "grammar.json")
        done = json.loads(path.read_text()) if path.exists() else {}
        cards = fin.video(vdir)
        for i, c in enumerate(cards):
            if not c["needs_grammar"] or c["skip"] or (
                    not args.out and done.get(c["id"], {}).get("hanzi") == c["hanzi"]):
                continue
            rid = f"{vdir.name}|{c['id']}"
            info[rid] = (vdir, c)
            reqs.append(llm.Request(rid, SYSTEM, prompt(
                c, cards[i - 1]["hanzi"] if i else "",
                cards[i + 1]["hanzi"] if i + 1 < len(cards) else ""), SCHEMA))
    print(f"{len(reqs)} cards need a note", file=sys.stderr)
    backend = args.backend
    if args.sample:
        reqs = random.Random(args.seed).sample(reqs, min(args.sample, len(reqs)))
        backend = backend.replace("claude-batch:", "claude:")

    sample_out = {}

    def save(results):
        if args.out:
            for rid, v in results.items():
                sample_out[rid] = {"hanzi": info[rid][1]["hanzi"], "note": v["note"].strip()}
            args.out.write_text(json.dumps(sample_out, ensure_ascii=False, indent=1, sort_keys=True))
            return
        by_video = {}
        for rid, v in results.items():
            vdir, c = info[rid]
            by_video.setdefault(vdir, {})[c["id"]] = {"hanzi": c["hanzi"], "note": v["note"].strip()}
        for vdir, vs in by_video.items():
            path = pass_path(vdir, "grammar.json")
            old = json.loads(path.read_text()) if path.exists() else {}
            llm.write_json(path, old | vs, ensure_ascii=False, indent=1, sort_keys=True)

    llm.run(reqs, backend, save, effort=args.effort, jobs=args.jobs, verbose=bool(args.sample),
            state=state_path("grammar_batch.json"))


if __name__ == "__main__":
    main()
