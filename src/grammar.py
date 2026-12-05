#!/usr/bin/env python3
"""Grammar notes for cards marked needs_grammar, written by Claude Sonnet 5.5
-> passes/grammar.json ({"<card id>": {"hanzi", "note"}}).

Reads finalized cards.json directly (run finalize.py first). A note is kept
only while the card's hanzi matches what it was written for.

usage:
  grammar.py VIDEO_DIR... --sample N   N random cards now, printed
  grammar.py VIDEO_DIR...              every marked card without a note (Message Batches)
  grammar.py VIDEO_DIR... --keys FILE  only cards from listed source keys
"""
import argparse
import random
import sys
from pathlib import Path

import llm
from finalize import finalize_video
from paths import load_json, pass_path, state_path, write_json

DEFAULT_BACKEND = "claude-batch:claude-sonnet-5-5"

SYSTEM = """You write the grammar note of a Mandarin sentence flashcard for an English-speaking learner. The learner sees the hanzi, pinyin, English translation, and word glosses; explain ONLY what those don't make obvious: how the key construction(s) make the sentence mean what it means.

Format, plain text, terse:
- One line per construction in focus: "X = explanation." One or two short sentences on what it does here; an English parallel or a common misreading (是 that is emphatic rather than "to be", 去 before a verb that isn't physical going) only when it helps.
- 1-3 lines in all. No restated translation, no headings, no pinyin, no general lessons.
- Never mention "the breakdown", "the glosses", or "the card".
- Name a grammar term (e.g. result complement, degree complement) only when sure of it; otherwise just explain how it works.
- If the previous card already explains a construction, don't repeat it—cover only what is new here (or return "" if nothing new remains).

Example
Sentence: 但是我本来就是很喜欢独立地去学
Note:
本来就 = "already, by nature": it was true all along, so "I've always been like this".
是 is emphatic, not "to be": like stressing "I *do* like…".
独立地 = "independently": 地 turns an adjective into an adverb before a verb, like "-ly". 去学 = "go about learning": 去 before a verb marks taking action, not physical going."""

SCHEMA = {
    "type": "object",
    "properties": {"note": {"type": "string"}},
    "required": ["note"],
    "additionalProperties": False,
}


def prompt(card, before, after, prev_note=""):
    words = "\n".join(f"  {w['word']} {w['pinyin']}: {w['gloss']}" for w in card["words"])
    lines = [f"Line before: {before}", f"Line after: {after}"]
    if prev_note:
        lines.append(f"Previous card already explains: {prev_note}")
    lines += [
        "",
        f"Sentence: {card['hanzi']}",
        f"Pinyin: {card['pinyin']}",
        f"English: {card['english']}",
        f"Words:\n{words}",
        f"In focus: {card['grammar_focus'] or '(the sentence’s key construction)'}",
    ]
    return "\n".join(lines)


def _load_cards(vdir):
    p = vdir / "cards.json"
    if not p.exists():
        finalize_video(vdir)
    return load_json(p, [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dirs", type=Path, nargs="+")
    ap.add_argument("--backend", default=DEFAULT_BACKEND)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--sample", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, help="write results here (JSON) instead of grammar.json")
    ap.add_argument("--keys", type=Path, help="JSON {video: [source start keys]}: only those cards")
    args = ap.parse_args()

    only = load_json(args.keys) if args.keys else None
    reqs, info = [], {}
    for vdir in args.video_dirs:
        done = load_json(pass_path(vdir, "grammar.json"))
        cards = _load_cards(vdir)
        for i, c in enumerate(cards):
            if not c["needs_grammar"] or c["skip"] or c.get("fail"):
                continue
            if only is not None and not {k for k, _, _ in c["sources"]} <= set(only.get(vdir.name, ())):
                continue
            if not args.out and done.get(c["id"], {}).get("hanzi") == c["hanzi"]:
                continue
            prev_note = ""
            if i:
                pc = cards[i - 1]
                prev_note = (done.get(pc["id"], {}).get("note")
                             or (pc.get("grammar_focus") if pc.get("needs_grammar") else ""))
            rid = f"{vdir.name}|{c['id']}"
            info[rid] = (vdir, c)
            reqs.append(llm.Request(
                rid, SYSTEM,
                prompt(c, cards[i - 1]["hanzi"] if i else "",
                       cards[i + 1]["hanzi"] if i + 1 < len(cards) else "", prev_note),
                SCHEMA,
            ))

    print(f"{len(reqs)} cards need a note", file=sys.stderr)
    if args.sample:
        reqs = random.Random(args.seed).sample(reqs, min(args.sample, len(reqs)))
    if args.dry_run:
        print(SYSTEM)
        for r in reqs:
            print(f"--- {r.id}\n{r.user}")
        return

    sample_out = {}

    def save(results):
        if args.out:
            for rid, v in results.items():
                if rid in info:
                    sample_out[rid] = {"hanzi": info[rid][1]["hanzi"], "note": v["note"].strip()}
            write_json(args.out, sample_out, ensure_ascii=False, indent=1, sort_keys=True)
            return
        by_video = {}
        for rid, v in results.items():
            if rid not in info:
                continue
            vdir, c = info[rid]
            by_video.setdefault(vdir, {})[c["id"]] = {"hanzi": c["hanzi"], "note": v["note"].strip()}
        for vdir, vs in by_video.items():
            path = pass_path(vdir, "grammar.json")
            old = load_json(path)
            write_json(path, old | vs, ensure_ascii=False, indent=1, sort_keys=True)

    backend = llm.sync_backend(args.backend) if (args.sample or args.keys) else args.backend
    llm.run(reqs, backend, save, effort=args.effort, jobs=args.jobs,
            verbose=bool(args.sample), state=state_path("grammar_batch.json"))


if __name__ == "__main__":
    main()
