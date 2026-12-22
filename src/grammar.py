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
from paths import batch_state_path, load_json, matches_keys, pass_path, write_json

DEFAULT_BACKEND = llm.SONNET_BACKEND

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


def collect_grammar_entries(cards, gpath, *, only=None, vdir_name=None,
                            same_group=None, use_context=True):
    """Build grammar-pass entries [(rid, gpath, cid, card, before, after, prev_note)] for cards needing notes."""
    done, entries = load_json(gpath), []
    for i, c in enumerate(cards):
        if not c.get("needs_grammar") or c.get("skip") or c.get("fail") or c.get("learnable") is False:
            continue
        if only is not None and not matches_keys([k for k, _, _ in c["sources"]], only, vdir_name):
            continue
        if (done.get(c["id"]) or {}).get("hanzi") == c["hanzi"]:
            continue
        pc = cards[i - 1] if use_context and i and (same_group is None or same_group(cards[i - 1], c)) else None
        nc = (cards[i + 1] if use_context and i + 1 < len(cards)
              and (same_group is None or same_group(c, cards[i + 1])) else None)
        prev_note = ((done.get(pc["id"]) or {}).get("note")
                     or (pc["grammar_focus"] if pc.get("needs_grammar") else "")) if pc else ""
        rid = f"{vdir_name}|{c['id']}" if vdir_name else c["id"]
        entries.append((rid, gpath, c["id"], c, pc["hanzi"] if pc else "", nc["hanzi"] if nc else "", prev_note))
    return entries


def run_grammar_pass(entries, backend, *, effort="low", jobs=4, state=None,
                     verbose=False, dry_run=False, sample=None, seed=0):
    """Run Sonnet grammar notes for `entries`: list of (rid, path, key, card, before, after, prev_note).
    Persists notes per `path` atomically and keeps unclaimed batch results."""
    reqs, info = [], {}
    for rid, path, key, card, before, after, prev_note in entries:
        info[rid] = (Path(path), key, card["hanzi"])
        reqs.append(llm.Request(rid, SYSTEM, prompt(card, before, after, prev_note), SCHEMA))

    if sample:
        reqs = random.Random(seed).sample(reqs, min(sample, len(reqs)))
    if dry_run:
        print(SYSTEM)
        for r in reqs:
            print(f"--- {r.id}\n{r.user}")
        return

    def save(results):
        by_path, unclaimed = {}, []
        for rid, v in results.items():
            if rid not in info:
                unclaimed.append(rid)
                continue
            path, key, hanzi = info[rid]
            by_path.setdefault(path, {})[key] = {"hanzi": hanzi, "note": v["note"].strip()}
        for path, vs in by_path.items():
            write_json(path, load_json(path) | vs, ensure_ascii=False, indent=1, sort_keys=True)
        return unclaimed

    llm.run(reqs, backend, save, effort=effort, jobs=jobs, verbose=verbose, state=state)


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
    entries = []
    for vdir in args.video_dirs:
        p = vdir / "cards.json"
        if not p.exists():
            finalize_video(vdir)
        entries.extend(collect_grammar_entries(
            load_json(p, []), pass_path(vdir, "grammar.json"), only=only, vdir_name=vdir.name,
        ))

    print(f"{len(entries)} cards need a note", file=sys.stderr)
    backend = llm.resolve_backend(args.backend, sync=bool(args.sample or args.keys))
    run_grammar_pass(
        entries, backend, effort=args.effort, jobs=args.jobs,
        state=batch_state_path("grammar_batch", args.video_dirs),
        verbose=bool(args.sample), dry_run=args.dry_run, sample=args.sample, seed=args.seed,
    )


if __name__ == "__main__":
    main()
