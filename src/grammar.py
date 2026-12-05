#!/usr/bin/env python3
"""Grammar notes for marked cards (Claude Sonnet 5.5, Message Batches)
-> passes/grammar.json ({"<card id>": {"hanzi", "note"}}).

usage:
  grammar.py VIDEO_DIR... [--sample N] [--keys FILE] [--dry-run]
"""
import argparse
import random
import sys
from pathlib import Path

import llm
from finalize import finalize_video
from paths import batch_state_path, load_json, pass_path, write_json

DEFAULT_BACKEND = "claude-batch:claude-sonnet-5-5"

SYSTEM = """You write the grammar note of a Mandarin sentence flashcard for an English-speaking learner. The learner sees the hanzi, pinyin, English translation, and word glosses; explain ONLY what those don't make obvious: how the key construction(s) make the sentence mean what it means.

Format, plain text, terse:
- One line per construction in focus: "X = explanation." One or two short sentences on what it does here; an English parallel or a common misreading (是 that is emphatic rather than "to be", 去 before a verb that isn't physical going) only when it helps.
- 1-3 lines in all. No restated translation, no headings, no pinyin, no general lessons.
- Never mention "the breakdown", "the glosses", or "the card".
- Name a grammar term (e.g. result complement, degree complement) only when sure of it; otherwise just explain how it works. Only call 是 emphatic when it truly stresses a verb/adjective rather than acting as the ordinary copula "to be".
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
    return "\n".join(lines + [
        "", f"Sentence: {card['hanzi']}", f"Pinyin: {card['pinyin']}", f"English: {card['english']}",
        f"Words:\n{words}", f"In focus: {card['grammar_focus'] or '(the sentence’s key construction)'}",
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dirs", type=Path, nargs="+")
    ap.add_argument("--backend", default=DEFAULT_BACKEND)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--sample", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keys", type=Path, help="JSON {video: [source start keys]}: only those cards")
    args = ap.parse_args()

    only = load_json(args.keys) if args.keys else None
    reqs, info = [], {}
    for vdir in args.video_dirs:
        p = vdir / "cards.json"
        if not p.exists():
            finalize_video(vdir)
        done, cards = load_json(pass_path(vdir, "grammar.json")), load_json(p, [])
        for i, c in enumerate(cards):
            if not c["needs_grammar"] or c["skip"] or c.get("fail"):
                continue
            if only is not None and not {k for k, _, _ in c["sources"]} <= set(only.get(vdir.name, ())):
                continue
            if (done.get(c["id"]) or {}).get("hanzi") == c["hanzi"]:
                continue
            pc = cards[i - 1] if i else None
            prev_note = ((done.get(pc["id"]) or {}).get("note")
                         or (pc["grammar_focus"] if pc and pc.get("needs_grammar") else "")) if pc else ""
            rid = f"{vdir.name}|{c['id']}"
            info[rid] = (vdir, c)
            reqs.append(llm.Request(
                rid, SYSTEM,
                prompt(c, pc["hanzi"] if pc else "",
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

    def save(results):
        by_video = {}
        for rid, v in results.items():
            if rid not in info:
                print(f"  skipped grammar result for {rid}: not in this run", flush=True)
                continue
            vdir, c = info[rid]
            by_video.setdefault(vdir, {})[c["id"]] = {"hanzi": c["hanzi"], "note": v["note"].strip()}
        for vdir, vs in by_video.items():
            path = pass_path(vdir, "grammar.json")
            write_json(path, load_json(path) | vs, ensure_ascii=False, indent=1, sort_keys=True)

    backend = llm.sync_backend(args.backend) if (args.sample or args.keys) else args.backend
    llm.run(reqs, backend, save, effort=args.effort, jobs=args.jobs,
            verbose=bool(args.sample), state=batch_state_path("grammar_batch", args.video_dirs))


if __name__ == "__main__":
    main()
