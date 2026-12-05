#!/usr/bin/env python3
"""Listen to flagged cards with Gemini Flash and correct hanzi/pinyin, then
re-generate English/words (and pinyin if Gemini didn't supply one) for changed
cards with Claude Haiku 5.5 -> passes/audio_check.json.

Reads finalized cards.json (run finalize.py first); after Gemini finishes,
re-finalizes touched videos so changed cards get rechecked by Haiku. Both
Gemini and Haiku batches persist results immediately to passes/audio_check.json.

usage:
  audio_check.py VIDEO_DIR... --sample N   N random flagged cards, printed
  audio_check.py VIDEO_DIR...              all pending flagged cards
  audio_check.py VIDEO_DIR... --keys FILE  only cards from listed source keys
"""
import argparse
import random
import sys
from pathlib import Path

import llm
from build_deck import slice_audio
from cards import pick_problems
from cleanup import SCHEMA as TEXT_SCHEMA, reask_prompt, system_for
from dictionary import dict_for
from finalize import finalize_video
from paths import CJK_RE, load_json, pass_path, state_path, write_json

DEFAULT_BACKEND = "gemini:gemini-3.8-flash"
TEXT_BACKEND = "claude-batch:claude-haiku-5-5"

SYSTEM = """You check one Mandarin flashcard against its audio clip. The clip was cut around the card's subtitle, so it may start or end with a word or two of the neighbouring lines: those are not part of the card.

Return only what the audio settles:
- audio: match (the clip holds the whole card) | partial (part of the card is missing from the clip) | mismatch (the clip holds other speech).
The hanzi and pinyin come from the video's subtitles. Trust them unless you are confident the clip says otherwise; when you are, overwrite them.
- hanzi: "" if the hanzi are right. Else the corrected line: fix characters the clip shows are wrong or missing, keeping the author's wording and fillers left out. Leave punctuation alone unless the audio clearly calls for a different break (a clear pause or question intonation). Never move words across a card's edges. Characters that sound the same (他/她/它, 的/地/得, 在/再) can't be told apart by ear: change one only when the sentence makes it wrong.
- pinyin: "" if the pinyin is right. Else the pinyin of the (corrected) hanzi with readings and tones as spoken (行 xíng/háng, 得 de/děi, 还 hái/huán, neutral tones), spaced by word in the same format.
- fumbled: true when the card can't be made right from this clip (the clip holds other speech, is unintelligible, or you can't tell what the line should be); the card is then dropped. Else false.
- reason: for any change, a concrete sentence explaining what was heard vs what was written (never just "ok"). If nothing changed, "ok".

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


def prompt(card, before, after):
    return "\n".join([
        f"Line before: {before}",
        f"Line after: {after}", "",
        f"hanzi: {card['hanzi']}",
        f"pinyin: {card['pinyin']}",
        f"english: {card['english']}",
        "Why it was flagged: " + "; ".join(card["flags"].values()),
    ])


def _load_cards(vdir):
    p = vdir / "cards.json"
    if not p.exists():
        finalize_video(vdir)
    return load_json(p, [])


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
        done = load_json(pass_path(vdir, "audio_check.json"))
        cards = _load_cards(vdir)
        for i, c in enumerate(cards):
            if not c["flags"] or c["skip"]:
                continue
            if only is not None and not {k for k, _, _ in c["sources"]} <= set(only.get(vdir.name, ())):
                continue
            orig_hanzi = c.get("hanzi_orig", c["hanzi"])
            old = done.get(c["id"])
            if old and old.get("input_hanzi") == orig_hanzi and not args.redo:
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
        requests_.append(llm.Request(
            rid, SYSTEM, prompt(c, before, after), SCHEMA,
            audio=[("audio/mp3", clip.read_bytes())],
        ))

    touched_videos = set()

    def save(results):
        by_video = {}
        for rid, v in results.items():
            vdir, c = info[rid]
            v["input_hanzi"] = c.get("hanzi_orig", c["hanzi"])
            v["flags"] = c["flags"]
            by_video.setdefault(vdir, {})[c["id"]] = v
            touched_videos.add(vdir)
        for vdir, vs in by_video.items():
            path = pass_path(vdir, "audio_check.json")
            old = load_json(path)
            write_json(path, old | vs, ensure_ascii=False, indent=1, sort_keys=True)

    llm.run(requests_, args.backend, save, effort=args.thinking, jobs=args.jobs,
            verbose=bool(args.sample))

    recheck_dirs = (sorted(touched_videos) if args.sample
                    else list(args.video_dirs))
    for vdir in touched_videos:
        finalize_video(vdir)
    recheck(args, recheck_dirs)


def _recheck_prompt(c, before, after, dic, locked_pinyin):
    ws = dic.segment(c["hanzi"])
    extra_words = list(dict.fromkeys(ws + [y for x in ws for y in dic.glued(x)]))
    py_rule = (f"Keep this exact pinyin ({c['pinyin']}) and pick dictionary entries matching it."
               if locked_pinyin else
               "Write the proper spaced pinyin for this hanzi and pick matching dictionary entries.")
    return "\n".join([
        f"This card's hanzi was verified by listening to its clip, so it is right. "
        f"Return it as one card with exactly this hanzi. {py_rule}",
        f"Line before: {before}",
        f"Line after: {after}", "",
        f"hanzi: {c['hanzi']}",
        f"pinyin: {c['pinyin']}",
        f"English of the uncorrected line {c.get('hanzi_orig', c['hanzi'])}: {c['english']}",
        f"words: {' '.join(ws)}", "",
        "Dictionary:", *[dic.describe(x) for x in extra_words],
    ])


def _pack_text(c, answer, w, dic, attempt):
    got = (answer.get("cards") or [{}])[0]
    return {
        "hanzi": c["hanzi"],
        "pinyin": got.get("pinyin", "").strip() or c["pinyin"],
        "english": got.get("english", "").strip(),
        "words": [[x["w"], *dic.parse_choice(x["entry"], x["glosses"])]
                  for x in got.get("words", []) if CJK_RE.search(x["w"])],
        "needs_grammar": bool(got.get("needs_grammar")),
        "grammar_focus": got.get("grammar_focus", "").strip(),
        "flag": got.get("flag", ""),
        "problems": pick_problems(w, answer, dic),
        "attempt": attempt,
        "raw": answer,
    }


def recheck(args, video_dirs):
    """Cards changed by audio_check (or with word/reading flags remaining) get
    fresh English, words, and pinyin from Haiku, with one re-ask. Results are
    persisted to passes/audio_check.json after EACH batch."""
    todo = {}
    for vdir in video_dirs:
        dic = dict_for(vdir)
        system = system_for(vdir)
        cards = _load_cards(vdir)
        done = load_json(pass_path(vdir, "audio_check.json"))
        for i, c in enumerate(cards):
            if not c.get("needs_recheck") or c.get("skip"):
                continue
            fix = done.get(c["id"], {})
            locked_py = "pinyin" in c.get("audio_fixed", [])
            w = [{"start": c["start"], "hanzi": c["hanzi"], "pinyin": c["pinyin"],
                  "words": dic.default_words(c["hanzi"])}]
            first = _recheck_prompt(
                c, cards[i - 1]["hanzi"] if i else "",
                cards[i + 1]["hanzi"] if i + 1 < len(cards) else "", dic, locked_py,
            )
            todo[f"{vdir.name}|{c['id']}"] = (vdir, c, w, first, dic, system, fix)

    print(f"{len(todo)} changed cards: English and words from Haiku", file=sys.stderr)
    if not todo:
        return

    attempt = [1]

    def save_text(results):
        by_video = {}
        for rid, ans in results.items():
            if rid not in todo:
                continue
            vdir, c, w, _, dic, _, _ = todo[rid]
            by_video.setdefault(vdir, {})[c["id"]] = _pack_text(c, ans, w, dic, attempt[0])
        for vdir, vs in by_video.items():
            path = pass_path(vdir, "audio_check.json")
            done = load_json(path)
            for cid, t in vs.items():
                if cid in done:
                    done[cid]["text"] = t
            write_json(path, done, ensure_ascii=False, indent=1, sort_keys=True)

    backend = (llm.sync_backend(args.text_backend)
               if (args.sample or args.keys) else args.text_backend)

    # Batch 1: only send cards that don't already have an attempt>=1 text result.
    first_reqs = []
    for rid, (vdir, c, w, first, dic, system, fix) in todo.items():
        prev = fix.get("text") or {}
        if prev.get("hanzi") == c["hanzi"] and prev.get("attempt", 0) >= 1:
            continue
        first_reqs.append(llm.Request(rid, system, first, TEXT_SCHEMA))

    llm.run(first_reqs, backend, save_text, effort="low", jobs=args.jobs,
            verbose=bool(args.sample), state=state_path("audio_recheck.json"))

    # Batch 2 (re-ask): inspect persisted results on disk, re-ask any with problems once.
    reask_reqs = []
    for rid, (vdir, c, w, first, dic, system, _) in todo.items():
        done = load_json(pass_path(vdir, "audio_check.json"))
        t = (done.get(c["id"]) or {}).get("text") or {}
        if t.get("attempt", 0) >= 2 or not t.get("problems") or not t.get("raw"):
            continue
        reask_reqs.append(llm.Request(
            rid, system, reask_prompt(first, w, t["raw"], t["problems"], dic), TEXT_SCHEMA))

    print(f"{len(reask_reqs)} asked again", file=sys.stderr)
    if reask_reqs:
        attempt[0] = 2
        llm.run(reask_reqs, backend, save_text, effort="low", jobs=args.jobs,
                verbose=bool(args.sample), state=state_path("audio_recheck_again.json"))


if __name__ == "__main__":
    main()
