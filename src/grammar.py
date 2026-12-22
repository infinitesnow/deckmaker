#!/usr/bin/env python3
"""Grammar notes for marked cards (Claude Sonnet 5.5, Message Batches)
-> passes/grammar.json ({"<card id>": {"hanzi", "version", "note"}}).

usage:
  grammar.py VIDEO_DIR... [--sample N] [--keys FILE] [--dry-run]
"""
import argparse
import random
import sys
from functools import lru_cache
from pathlib import Path

import llm
from paths import RESOURCES, batch_state_path, load_json, matches_keys, pass_path, write_json

DEFAULT_BACKEND = llm.SONNET_BACKEND
PROMPT_VERSION = 2
KNOWN_GRAMMAR_PATH = RESOURCES / "known_grammar.txt"

SYSTEM_TEMPLATE = """You write the grammar note of a Mandarin sentence flashcard for an intermediate English-speaking learner (~3000 words). The learner sees the hanzi, pinyin, English translation, and word glosses.

Explain ONLY what stops this learner parsing the sentence. Never explain these known patterns unless used unusually: {known}.

Format, plain text, terse, 0-3 lines:
- If the structure is non-obvious, FIRST line: "Core: " + the sentence with dropped parts in [brackets] and spoken fillers/false starts removed.
- Then one line per issue: "X = explanation." for a construction, or plain prose for structure ("Subject omitted: the other ticket.", "包括X comes before 什么都, unlike English.").
- Return "" if nothing is non-obvious for this learner; do NOT invent a note just to fill space when the only grammar is on the known list.
- No restated translation, no headings, no pinyin, no general lessons. Never mention "the breakdown", "the glosses", or "the card".
- Name a grammar term only when sure of it; otherwise just explain how it works.
- If the previous card already explains a point, don't repeat it—cover only what is new here (or return "" if nothing new remains).

Example (structure)
Sentence: 比这个八十块钱便宜点，这个票价八十。
Note:
Core: [那个]比这个八十块钱[的]便宜点，这个票价八十。
Subject omitted: the other ticket. 这个八十块钱 = "this 80-yuan one", one noun phrase.

Example (nothing to say — basic)
Sentence: 我们明天一起去吧。
Note: ""

Example (nothing to say — known pattern used normally)
Sentence: 然后他就把那两百也转给她了。
Note: \"\""""

SCHEMA = {
    "type": "object",
    "properties": {"note": {"type": "string"}},
    "required": ["note"],
    "additionalProperties": False,
}


@lru_cache(maxsize=1)
def known_grammar_patterns(path=KNOWN_GRAMMAR_PATH):
    """Load the learner's known grammar patterns from resources/known_grammar.txt."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return tuple(s for line in lines if (s := line.strip()) and not s.startswith("#"))


def known_grammar_text(path=KNOWN_GRAMMAR_PATH):
    return ", ".join(known_grammar_patterns(path))


def system_prompt(path=KNOWN_GRAMMAR_PATH):
    return SYSTEM_TEMPLATE.format(known=known_grammar_text(path))


SYSTEM = system_prompt()


def is_fresh(entry, hanzi):
    """True when a passes/grammar.json entry matches `hanzi` and current PROMPT_VERSION."""
    return bool(entry) and entry.get("hanzi") == hanzi and entry.get("version") == PROMPT_VERSION


def valid_note(entry, hanzi, *, needs_grammar=True):
    """Return the grammar note string if this card needs one and has a fresh non-empty note."""
    if needs_grammar and is_fresh(entry, hanzi) and entry.get("note"):
        return entry["note"]
    return None


def prompt(card, before, after, prev_note=""):
    words = "\n".join(f"  {w['word']} {w['pinyin']}: {w['gloss']}" for w in card["words"])
    lines = [f"Line before: {before}", f"Line after: {after}"]
    if prev_note:
        lines.append(f"Previous card already explains: {prev_note}")
    return "\n".join(lines + [
        "", f"Sentence: {card['hanzi']}", f"Pinyin: {card['pinyin']}", f"English: {card['english']}",
        f"Words:\n{words}",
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
        if is_fresh(done.get(c["id"]), c["hanzi"]):
            continue
        pc = cards[i - 1] if use_context and i and (same_group is None or same_group(cards[i - 1], c)) else None
        nc = (cards[i + 1] if use_context and i + 1 < len(cards)
              and (same_group is None or same_group(c, cards[i + 1])) else None)
        prev_entry = done.get(pc["id"]) if pc else None
        prev_note = prev_entry["note"] if (pc and is_fresh(prev_entry, pc["hanzi"]) and prev_entry.get("note")) else ""
        rid = f"{vdir_name}|{c['id']}" if vdir_name else c["id"]
        entries.append((rid, gpath, c["id"], c, pc["hanzi"] if pc else "", nc["hanzi"] if nc else "", prev_note))
    return entries


def run_grammar_pass(entries, backend, *, effort="low", jobs=4, state=None,
                     verbose=False, dry_run=False, sample=None, seed=0):
    """Run Sonnet grammar notes for `entries`: list of (rid, path, key, card, before, after, prev_note).
    Persists notes per `path` atomically and keeps unclaimed batch results."""
    sys_p = system_prompt()
    reqs, info = [], {}
    for rid, path, key, card, before, after, prev_note in entries:
        info[rid] = (Path(path), key, card["hanzi"])
        reqs.append(llm.Request(rid, sys_p, prompt(card, before, after, prev_note), SCHEMA))

    if sample:
        reqs = random.Random(seed).sample(reqs, min(sample, len(reqs)))
    if dry_run:
        print(sys_p)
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
            by_path.setdefault(path, {})[key] = {
                "hanzi": hanzi, "version": PROMPT_VERSION, "note": v["note"].strip(),
            }
        for path, vs in by_path.items():
            write_json(path, load_json(path) | vs, ensure_ascii=False, indent=1, sort_keys=True)
        return unclaimed

    llm.run(reqs, backend, save, effort=effort, jobs=jobs, verbose=verbose, state=state)


def main():
    from finalize import finalize_video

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
