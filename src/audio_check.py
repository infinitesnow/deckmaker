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
from finalize import finalizer_for
from paths import DECK, deck_of, pass_path, state_path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BACKEND = "gemini:gemini-3.8-flash"
TEXT_BACKEND = "claude-batch:claude-haiku-5-5"  # English and word picks of cards Gemini changed

SYSTEM = """You check one Mandarin flashcard against its audio clip. The clip was cut around the card's subtitle, so it may start or end with a word or two of the neighbouring lines: those are not part of the card.

Return only what the audio settles:
- audio: match (the clip holds the whole card) | partial (part of the card is missing from the clip) | mismatch (the clip holds other speech).
The hanzi and pinyin are the subtitles the video's author wrote (read off the screen, or typed captions). Trust them unless you are confident the clip says otherwise; when you are, overwrite them.
- hanzi: "" if the hanzi are right. Else the corrected line: fix characters the clip shows are wrong or missing, keeping the author's wording, fillers left out, and punctuation. Characters that sound the same (他/她/它, 的/地/得, 在/再) can't be told apart by ear: change one only when the sentence makes it wrong.
- pinyin: "" if the pinyin is right. Else the pinyin of the (corrected) hanzi with readings and tones as spoken (行 xíng/háng, 得 de/děi, 还 hái/huán, neutral tones), in the same format.
- fumbled: true when the card can't be made right from this clip (the clip holds other speech, is unintelligible, or you can't tell what the line should be); the card is then dropped. Else false.
- reason: one short sentence on what you changed, or "ok".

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
    lines = [f"Line before: {before}", f"Line after: {after}", "",
             f"hanzi: {card['hanzi']}", f"pinyin: {card['pinyin']}", f"english: {card['english']}",
             "Why it was flagged: " + "; ".join(card["flags"].values())]
    if card.get("clip"):
        lines.append(f"(an earlier check called the clip {card['clip']})")
    return "\n".join(lines)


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
    ap.add_argument("--keys", type=Path, help='JSON {video: [source start keys]}: only cards from those')
    args = ap.parse_args()

    only = json.loads(args.keys.read_text()) if args.keys else None
    reqs, info = [], {}
    for vdir in args.video_dirs:
        path = pass_path(vdir, "audio_check.json")
        done = json.loads(path.read_text()) if path.exists() else {}
        cards = finalizer_for(vdir).video(vdir)
        for i, c in enumerate(cards):
            if not c["flags"] or c["skip"]:
                continue
            if only is not None and not {k for k, _, _ in c["sources"]} <= set(only.get(vdir.name, ())):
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
        requests_.append(llm.Request(rid, SYSTEM, prompt(c, before, after), SCHEMA,
                                     audio=[("audio/mp3", clip.read_bytes())]))

    def save(results):
        by_video = {}
        for rid, v in results.items():
            vdir, c = info[rid]
            v["input_hanzi"] = c.get("hanzi_ocr", c["hanzi"])
            v["flags"] = c["flags"]
            by_video.setdefault(vdir, {})[c["id"]] = v
        for vdir, vs in by_video.items():
            path = pass_path(vdir, "audio_check.json")
            old = json.loads(path.read_text()) if path.exists() else {}
            llm.write_json(path, old | vs, ensure_ascii=False, indent=1, sort_keys=True)

    llm.run(requests_, args.backend, save, effort=args.thinking, jobs=args.jobs, verbose=bool(args.sample))
    recheck(args, [vdir for vdir in args.video_dirs
                        if not args.sample or any(vdir == r[0] for r in reqs)])


def recheck(args, video_dirs):
    """Cards whose hanzi or pinyin the audio pass changed get their English and
    word picks from the text model (cleanup.py's prompt, one card), with the
    same checks and one re-ask; saved under "text" in audio_check.json."""
    from cleanup import SCHEMA as TEXT_SCHEMA, SOURCE_TEXT, SYSTEM as TEXT_SYSTEM, pick_problems, reask_prompt
    todo = {}
    for vdir in video_dirs:
        fin = finalizer_for(vdir)
        system = TEXT_SYSTEM.format(source=SOURCE_TEXT["captions" if DECK[deck_of(vdir)]["captions"] else "mc"])
        cards = fin.video(vdir)
        for i, c in enumerate(cards):
            if not c.get("needs_recheck"):  # changed by the audio pass, or a reading still off
                continue
            w = [{"start": c["start"], "hanzi": c["hanzi"], "pinyin": c["pinyin"],
                  "words": fin.default_words(c["hanzi"])}]
            ws = [x["word"] for x in w[0]["words"]]
            first = "\n".join([
                "This card's hanzi and pinyin were checked by listening to its clip, so they are right. "
                "Return it as one card with exactly this hanzi: its English and words, each word with the "
                "entry whose reading matches this pinyin (flag, grammar as usual).",
                f"Line before: {cards[i - 1]['hanzi'] if i else ''}",
                f"Line after: {cards[i + 1]['hanzi'] if i + 1 < len(cards) else ''}", "",
                f"hanzi: {c['hanzi']}", f"pinyin: {c['pinyin']}",
                f"English of the uncorrected line {c.get('hanzi_ocr', c['hanzi'])}: {c['english']}",
                f"words: {' '.join(ws)}", "", "Dictionary:",
                *[fin.dic.describe(x) for x in dict.fromkeys(ws)]])
            todo[f"{vdir.name}|{c['id']}"] = (vdir, c, w, first, fin, system)
    print(f"{len(todo)} changed cards: English and words from the text model", file=sys.stderr)
    if not todo:
        return
    answers = {}

    def keep(results):
        answers.update(results)

    backend = args.text_backend
    if (args.sample or args.keys) and backend.startswith("claude-batch:"):
        backend = "claude:" + backend.split(":", 1)[1]  # a test runs synchronously
    llm.run([llm.Request(rid, t[5], t[3], TEXT_SCHEMA) for rid, t in todo.items()],
            backend, keep, effort="low", jobs=args.jobs, verbose=bool(args.sample),
            state=state_path("audio_recheck.json"))
    again = {rid: pick_problems(todo[rid][2], a, todo[rid][4].dic) for rid, a in answers.items()}
    again = {rid: p for rid, p in again.items() if p}
    print(f"{len(again)} asked again", file=sys.stderr)
    llm.run([llm.Request(rid, todo[rid][5], reask_prompt(todo[rid][3], todo[rid][2], answers[rid], p, todo[rid][4].dic),
                         TEXT_SCHEMA) for rid, p in again.items()],
            backend, keep, effort="low", jobs=args.jobs, verbose=bool(args.sample),
            state=state_path("audio_recheck_again.json"))
    by_video = {}
    for rid, a in answers.items():
        vdir, c, w, _, fin, _ = todo[rid]
        got = (a.get("cards") or [{}])[0]
        by_video.setdefault(vdir, {})[c["id"]] = {
            "hanzi": c["hanzi"], "pinyin": c["pinyin"], "english": got.get("english", ""),
            "words": [[x["w"], *fin.dic.parse_choice(x["entry"], x["glosses"])] for x in got.get("words", [])],
            "flag": got.get("flag", ""), "problems": pick_problems(w, a, fin.dic)}
    for vdir, vs in by_video.items():
        path = pass_path(vdir, "audio_check.json")
        done = json.loads(path.read_text())
        for cid, t in vs.items():
            done[cid]["text"] = t
        llm.write_json(path, done, ensure_ascii=False, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
