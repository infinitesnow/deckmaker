#!/usr/bin/env python3
"""Listen to flagged cards with Gemini Flash and correct hanzi/pinyin, then
re-generate English/words/pinyin on changed cards with Claude Haiku 5.5
-> passes/audio_check.json.

usage:
  audio_check.py VIDEO_DIR... [--sample N] [--keys FILE] [--redo]
"""
import argparse
import random
import sys
from pathlib import Path

import llm
from build_deck import slice_audio
from cleanup import SCHEMA as TEXT_SCHEMA, reask_prompt, system_for
from dictionary import dict_for
from finalize import finalize_video, pick_problems
from paths import batch_state_path, load_json, pass_path, write_json

DEFAULT_BACKEND = "gemini:gemini-3.8-flash"
TEXT_BACKEND = "claude-batch:claude-haiku-5-5"

SYSTEM = """You check one Mandarin flashcard against its audio clip. The clip was cut around the card's subtitle, so it may start or end with a word or two of the neighbouring lines: those are not part of the card.

Return only what the audio settles:
- audio: match (the clip holds the whole card) | partial (part of the card is missing from the clip) | mismatch (the clip holds other speech).
The hanzi and pinyin come from the video's subtitles. Trust them unless you are confident the clip says otherwise; when you are, overwrite them.
- hanzi: "" if the hanzi are right. Else the corrected line: fix characters the clip shows are wrong or missing, keeping the author's wording and fillers left out. Leave punctuation alone unless the audio clearly calls for a different break (a clear pause or question intonation). Never move words across a card's edges, don't delete trailing words just because a partial clip cuts off early, and don't mistake grammatical repeats (like 正在 + 在…) for stutters. Characters that sound the same (他/她/它, 的/地/得, 在/再) can't be told apart by ear: change one only when the sentence makes it wrong.
- pinyin: "" if the pinyin is right. Else the pinyin of the (corrected) hanzi with readings and tones as spoken (行 xíng/háng, 得 de/děi, 还 hái/huán, neutral tones), spaced by word and keeping punctuation (commas, question marks, periods) matching the hanzi.
- fumbled: true when the card can't be made right from this clip (the clip holds other speech, is unintelligible, or you can't tell what the line should be); the card is then dropped. Else false.
- reason: for any change, a concrete explanation of what was heard vs what was written (never empty or "ok"). If nothing changed, "ok".

The author's subtitles leave out stutters, repeated words, restarts and fillers (呃, 嗯, 那个那个) on purpose: don't add them back."""

SCHEMA = {
    "type": "object",
    "properties": {
        "audio": {"type": "string", "enum": ["match", "partial", "mismatch"]},
        "hanzi": {"type": "string"},
        "pinyin": {"type": "string"},
        "fumbled": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["audio", "hanzi", "pinyin", "fumbled", "reason"],
    "additionalProperties": False,
}


def _load_cards(vdir):
    p = vdir / "cards.json"
    ac = pass_path(vdir, "audio_check.json")
    if not p.exists() or (ac.exists() and ac.stat().st_mtime > p.stat().st_mtime):
        finalize_video(vdir)
    return load_json(p, [])


def _recheck_prompt(c, before, after, dic, locked_py):
    ws = dic.segment(c["hanzi"])
    all_w = list(dict.fromkeys(ws + [y for x in ws for y in dic.glued(x)]))
    py_rule = (f"Keep this exact pinyin ({c['pinyin']}) and pick matching dictionary entries."
               if locked_py else "Write proper spaced pinyin for this hanzi and pick matching entries.")
    return "\n".join([
        f"This card's hanzi was verified against its audio. Return it as one card with exactly this hanzi. {py_rule}",
        f"Line before: {before}", f"Line after: {after}", "",
        f"hanzi: {c['hanzi']}", f"pinyin: {c['pinyin']}",
        f"Previous English ({c.get('hanzi_orig', c['hanzi'])}): {c['english']}",
        f"words: {' '.join(ws)}", "",
        "Dictionary:", *[dic.describe(x) for x in all_w],
    ])


def recheck(args, video_dirs, only=None):
    """Run Haiku (with 1 re-ask) for cards changed by audio_check, persisting after each batch."""
    todo = {}
    for vdir in video_dirs:
        dic, sys_p = dict_for(vdir), system_for(vdir)
        cards, done = _load_cards(vdir), load_json(pass_path(vdir, "audio_check.json"))
        for i, c in enumerate(cards):
            if not c.get("needs_recheck") or c.get("skip"):
                continue
            if only is not None and not {k for k, _, _ in c["sources"]} <= set(only.get(vdir.name, ())):
                continue
            w = [{"start": c["start"], "hanzi": c["hanzi"], "words": dic.default_words(c["hanzi"])}]
            first = _recheck_prompt(c, cards[i - 1]["hanzi"] if i else "",
                                    cards[i + 1]["hanzi"] if i + 1 < len(cards) else "",
                                    dic, "pinyin" in c.get("audio_fixed", []))
            todo[f"{vdir.name}|{c['id']}"] = (vdir, c, w, first, dic, sys_p, done.get(c["id"], {}))

    print(f"{len(todo)} changed cards: English and words from Haiku", file=sys.stderr)
    if not todo:
        return
    attempt = [1]

    def save_text(results):
        by_video, unclaimed = {}, []
        for rid, ans in results.items():
            if rid not in todo:
                unclaimed.append(rid)
                continue
            vdir, c, w, _, dic, _, _ = todo[rid]
            cards_out = ans.get("cards") or []
            got = cards_out[0] if len(cards_out) == 1 else {}
            by_video.setdefault(vdir, {})[c["id"]] = {
                "input_hanzi": c["hanzi"],
                "hanzi": got.get("hanzi", ""), "pinyin": got.get("pinyin", "").strip() or c["pinyin"],
                "english": got.get("english", "").strip(), "words": got.get("words", []),
                "needs_grammar": bool(got.get("needs_grammar")),
                "grammar_focus": got.get("grammar_focus", "").strip(),
                "problems": pick_problems(w, ans, dic, single_card=True), "attempt": attempt[0], "raw": ans,
            }
        for vdir, vs in by_video.items():
            path = pass_path(vdir, "audio_check.json")
            done = load_json(path)
            for cid, t in vs.items():
                if cid in done:
                    done[cid]["text"] = t
            write_json(path, done, ensure_ascii=False, indent=1, sort_keys=True)
        return unclaimed

    backend = llm.sync_backend(args.text_backend) if (args.sample or args.keys) else args.text_backend
    reqs = [llm.Request(rid, sys_p, first, TEXT_SCHEMA)
            for rid, (_, c, _, first, _, sys_p, fix) in todo.items()
            if not ((fix.get("text") or {}).get("input_hanzi", (fix.get("text") or {}).get("hanzi")) == c["hanzi"]
                    and (fix.get("text") or {}).get("attempt", 0) >= 1)]
    llm.run(reqs, backend, save_text, effort="low", jobs=args.jobs,
            verbose=bool(args.sample), state=batch_state_path("audio_recheck", video_dirs))

    reask_reqs = []
    for rid, (vdir, c, w, first, dic, sys_p, _) in todo.items():
        t = (load_json(pass_path(vdir, "audio_check.json")).get(c["id"]) or {}).get("text") or {}
        if t.get("attempt", 0) < 2 and t.get("problems") and t.get("raw"):
            reask_reqs.append(llm.Request(rid, sys_p, reask_prompt(first, w, t["raw"], t["problems"], dic), TEXT_SCHEMA))
    print(f"{len(reask_reqs)} asked again", file=sys.stderr)
    if reask_reqs:
        attempt[0] = 2
        llm.run(reask_reqs, backend, save_text, effort="low", jobs=args.jobs,
                verbose=bool(args.sample), state=batch_state_path("audio_recheck_again", video_dirs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dirs", type=Path, nargs="+")
    ap.add_argument("--backend", default=DEFAULT_BACKEND)
    ap.add_argument("--thinking", default="low")
    ap.add_argument("--sample", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--text-backend", default=TEXT_BACKEND)
    ap.add_argument("--keys", type=Path, help="JSON {video: [source start keys]}: only those cards")
    args = ap.parse_args()

    only = load_json(args.keys) if args.keys else None
    reqs, info = [], {}
    for vdir in args.video_dirs:
        done, cards = load_json(pass_path(vdir, "audio_check.json")), _load_cards(vdir)
        for i, c in enumerate(cards):
            if not c["flags"] or c["skip"]:
                continue
            if only is not None and not {k for k, _, _ in c["sources"]} <= set(only.get(vdir.name, ())):
                continue
            orig = c.get("hanzi_orig", c["hanzi"])
            if not args.redo and (done.get(c["id"]) or {}).get("input_hanzi") == orig:
                continue
            reqs.append((vdir, i, c, cards))

    print(f"{len(reqs)} flagged cards to check", file=sys.stderr)
    if args.sample:
        reqs = random.Random(args.seed).sample(reqs, min(args.sample, len(reqs)))

    requests_ = []
    for vdir, i, c, cards in reqs:
        cid_safe = c["id"].replace(":", "_").replace("+", "p")
        clip = (vdir / "clips" / "check"
                / f"{vdir.name}_{cid_safe}_{int(c['start'] * 100)}_{int(c['end'] * 100)}.mp3")
        slice_audio(vdir / "audio.mka", c["start"], c["end"], clip)
        rid = f"{vdir.name}|{c['id']}"
        info[rid] = (vdir, c)
        user = "\n".join([
            f"Line before: {cards[i - 1]['hanzi'] if i else ''}",
            f"Line after: {cards[i + 1]['hanzi'] if i + 1 < len(cards) else ''}", "",
            f"hanzi: {c['hanzi']}", f"pinyin: {c['pinyin']}", f"english: {c['english']}",
            "Why it was flagged: " + "; ".join(c["flags"].values()),
        ])
        requests_.append(llm.Request(rid, SYSTEM, user, SCHEMA, audio=[("audio/mp3", clip.read_bytes())]))

    touched = set()

    def save(results):
        by_video = {}
        for rid, v in results.items():
            vdir, c = info[rid]
            v["input_hanzi"] = c.get("hanzi_orig", c["hanzi"])
            v["flags"] = c["flags"]
            by_video.setdefault(vdir, {})[c["id"]] = v
            touched.add(vdir)
        for vdir, vs in by_video.items():
            path = pass_path(vdir, "audio_check.json")
            write_json(path, load_json(path) | vs, ensure_ascii=False, indent=1, sort_keys=True)

    llm.run(requests_, args.backend, save, effort=args.thinking, jobs=args.jobs, verbose=bool(args.sample))
    for vdir in touched:
        finalize_video(vdir)
    recheck(args, sorted(touched) if args.sample else list(args.video_dirs), only=only)


if __name__ == "__main__":
    main()
