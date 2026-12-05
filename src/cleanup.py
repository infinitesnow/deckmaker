#!/usr/bin/env python3
"""Text pass over the cards: whole sentences, English for exactly the card,
vetted dictionary entries, which cards need a grammar note, and flags for the
audio pass. Results go to videos/<id>/cleanup.json; nothing else is changed.

A video's source cards (kept cues of classified.json) are cut into windows of
about 6 (cards.windows). For each window the model gets the cards (hanzi, card
pinyin, English, what the speech recognizer heard, the words) and the numbered
CC-CEDICT entries of the words, and returns the final cards:
  hanzi          the text of the card: source cards joined (a sentence spread
                 over several), or cut (two sentences); never rewritten
  english        a translation of exactly this card
  words          the words with the entry and glosses meant here
  needs_grammar  whether grammar.py should write a note (grammar_focus: what about)
  flag           why the card should be checked against its audio (audio_check.py)
Checked in code (check_window): the final cards must spell the window's source
text exactly (punctuation aside); cuts that leave a part under 4 characters are
undone; words must spell their card, entries and glosses must exist; English
must not be empty. A window failing the first check is left as it was.

cleanup.json: {"<first key of window>": {"keys": [...], "model": ..., "cards": [spec]}}
spec: {"pieces": [[key, a, b]], "english", "words": [[w, entry, [glosses]]],
       "needs_grammar", "grammar_focus", "flag", "flag_fields", "notes": [...]}

TODO (agreed 2026-12-05): absorb review.py, so new videos get a single model
pass. For videos without review.json: show the on-screen pinyin line
(pinyin_ocr) per card, let the model return a corrected hanzi line and a
corrected card pinyin, and apply them with classify.apply_review's guards
before check_window maps the pieces. Then run.py stops calling review.py.

usage:
  cleanup.py VIDEO_DIR... --sample N [--backend B]   N random windows now, printed
  cleanup.py VIDEO_DIR... [--backend B]              all pending windows
  cleanup.py VIDEO_DIR... --redo                     ignore saved results
Backends: see llm.py (default claude-batch:claude-haiku-5-5).
"""
import argparse
import json
import random
import sys
from pathlib import Path

import jieba

import llm
from cards import (CJK_RE, LETTERS, NAME_ENTRY, Dictionary, cjk, map_pieces, piece_text, reading_mismatches,
                   short_cuts, windows)
from classify import Classifier, load_names
from paths import DECK, deck_of, pass_path, state_path

ROOT = Path(__file__).resolve().parent.parent
CHECKS_VERSION = 2  # 2: glued words that aren't in the dictionary; an answer gets one re-ask per version
PROMPT_VERSION = 3  # 3: every gloss listed (2 cut entries at 8)
DEFAULT_BACKEND = "claude-batch:claude-haiku-5-5"
CONTEXT = 2  # neighbouring lines shown on each side

SOURCE_TEXT = {
    "mc": "the burned-in subtitles of Mandarin Corner videos (unscripted conversations and interviews; "
          "the hanzi, pinyin and English lines were OCR'd)",
    "captions": "the typed captions of Peppa Pig dubbed in Mandarin (a cartoon; short scripted lines)",
}

SYSTEM = """You clean up Mandarin sentence flashcards made from {source}. Each card plays a clip of its subtitle and shows the hanzi, the card pinyin, English, and a word-by-word dictionary breakdown. "heard" is what a speech recognizer heard in the clip: it writes homophones, digits and wrong names, drops fillers, and may catch words of the neighbouring lines.

You get a window of consecutive cards, numbered, between a few context lines. Return the final cards for the numbered cards, in order.

Cards. A card should hold one complete sentence: something a learner understands on its own. Join consecutive cards that are parts of one sentence (a clause cut off mid-way, an object or complement on the next card), however long it gets; keep a question and its answer apart. Cut a card in two only where it holds two complete sentences and each part is a sentence on its own; leave short tails (对！ 是吧 嗯嗯 好的) where they are. Otherwise keep the card. A final card's hanzi is the exact text of its parts in order: never change, add or drop a character.

english: a natural translation of exactly this card's hanzi, nothing from the context lines and nothing missing. Keep the subtitler's English when it already does that; rewrite it when it carries words of a neighbouring card, misses part of the card, or is missing or a watermark.

words: the card's words in order, spelling its Chinese characters exactly. The given split is a segmenter's guess: keep it where it's convincing and re-segment where it isn't, e.g. a phrase glued into one word that isn't in the dictionary (几张 is 几 + 张), or characters that don't form that word in this sentence (天才 in 天才刚亮 is 天 + 才). A name that isn't in the dictionary (a person, brand, place) stays one word with entry "NAME". For each word pick the dictionary entry (its letter) with the reading and meaning used in this sentence, and the numbers of the 1-2 glosses of that entry that fit. entry "" when the word isn't in the dictionary.

needs_grammar: true when a learner at the card's level couldn't work out how the sentence means what the English says from the words' glosses alone: a construction whose meaning isn't the sum of its words (本来就, emphatic 是, 地 before a verb, 去 before a verb, 把/被, result or potential complements, 是…的, 连…都, 不是…吗, 哪个…都). A question particle, a plain 了 or a softening particle at the end is not enough on its own. grammar_focus: those constructions in a few words, else "".

flag: one short sentence when the card doesn't hang together, so someone listens to the clip: hanzi, pinyin, word readings and English disagree; a character looks wrong for the sentence (homophone, look-alike); a reading is doubtful (行 xíng/háng, 得 de/děi, 还 hái/huán); or "heard" suggests a word is missing or the clip holds a different sentence. Else "". Recognizer slips alone are no reason, and neither are words of a neighbouring line heard at the start or end of the clip: flag a boundary only when words of this card seem missing from the clip. flag_fields: which of hanzi, pinyin, english, words, boundary are in doubt."""

FIELDS = ["hanzi", "pinyin", "english", "words", "boundary"]
SCHEMA = {
    "type": "object",
    "properties": {"cards": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "hanzi": {"type": "string"},
            "english": {"type": "string"},
            "words": {"type": "array", "items": {
                "type": "object",
                "properties": {"w": {"type": "string"}, "entry": {"type": "string"},
                               "glosses": {"type": "array", "items": {"type": "integer"}}},
                "required": ["w", "entry", "glosses"], "additionalProperties": False}},
            "needs_grammar": {"type": "boolean"},
            "grammar_focus": {"type": "string"},
            "flag": {"type": "string"},
            "flag_fields": {"type": "array", "items": {"type": "string", "enum": FIELDS}},
        },
        "required": ["hanzi", "english", "words", "needs_grammar", "grammar_focus", "flag",
                     "flag_fields"],
        "additionalProperties": False}}},
    "required": ["cards"],
    "additionalProperties": False,
}


def key(c):
    return f"{c['start']:.2f}"


def level_name(lv):
    return "HSK2" if lv <= 2 else "HSK3" if lv == 3 else "HSK4" if lv == 4 else "HSK5+"


class Video:
    """A video's source cards and saved results."""

    def __init__(self, vdir):
        self.dir = vdir
        self.cards = [c for c in json.loads((vdir / "classified.json").read_text()) if not c["skip"]]
        self.by_key = {key(c): c for c in self.cards}
        asr = pass_path(vdir, "asr.json")
        self.asr = json.loads(asr.read_text()) if asr.exists() else {}
        self.path = pass_path(vdir, "cleanup.json")
        self.saved = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.windows = windows(self.cards)

    def pending(self, redo=False):
        out = []
        for w in self.windows:
            wid = key(w[0])
            s = self.saved.get(wid)
            if redo or not s or s["keys"] != [key(c) for c in w] or s.get("version") != PROMPT_VERSION:
                out.append(w)
            elif not s.get("resent") and any("text mismatch" in n for n in s.get("notes", [])):
                out.append(w)  # the text kept changing: one fresh try (see resent)
        return out

    def neighbours(self, w):
        i = self.cards.index(w[0])
        j = i + len(w)
        return self.cards[max(0, i - CONTEXT):i], self.cards[j:j + CONTEXT]


def prompt(video, w, dic):
    before, after = video.neighbours(w)
    lines = ["Before:"] + [f"  {c['hanzi']}  ({c.get('english', '')})" for c in before] + [""]
    words = []
    for i, c in enumerate(w, 1):
        heard = video.asr.get(key(c), "")
        audio = c.get("review", {}).get("audio", "match")
        ws = [x["word"] for x in c["words"]]
        words += ws
        lines += [f"#{i} {c['hanzi']}",
                  f"   pinyin: {c['pinyin']}",
                  f"   english: {c.get('english', '') or '(missing)'}",
                  f"   heard: {heard}" + (f"  (an earlier check said the clip is {audio})"
                                          if audio in ("partial", "unclear") else ""),
                  f"   level: {level_name(c['level'])}   words: {' '.join(ws)}"]
    lines += ["", "After:"] + [f"  {c['hanzi']}" for c in after]
    words += [y for x in words for y in dic.glued(x)]  # the parts of glued words, to split them
    lines += ["", "Dictionary:"] + [dic.describe(x) for x in dict.fromkeys(words)]
    return "\n".join(lines)


def default_words(text, dic):
    return [[t, *dic.default(t)] for t in jieba.cut(text) if CJK_RE.search(t)]


def check_window(w, result, dic, by_key):
    """Model result for window w -> ([spec], [note]) after the code checks."""
    sources = [(key(c), c["hanzi"]) for c in w]
    got = result.get("cards") or []
    pieces = map_pieces(sources, [c["hanzi"] for c in got]) if got else None
    notes = []
    failed = ""
    if pieces is None:  # text changed: the window's cards fail (main gives it one fresh try)
        notes.append("text mismatch: window kept as is")
        failed = "the text model kept changing the text"
        got = [{"hanzi": c["hanzi"], "english": c.get("english", ""), "words": [],
                "needs_grammar": False, "grammar_focus": "", "flag": "", "flag_fields": []} for c in w]
        pieces = [[(key(c), 0, len(cjk_sig(c["hanzi"])))] for c in w]
    # undo cuts that leave a short part: merge the card with the next one
    while True:
        bad = short_cuts(pieces, by_key)
        if not bad:
            break
        i = min(bad)
        a, b = got[i], got[i + 1]
        got[i:i + 2] = [{"hanzi": a["hanzi"] + b["hanzi"],
                         "english": f"{a['english']} {b['english']}".strip(),
                         "words": a["words"] + b["words"],
                         "needs_grammar": a["needs_grammar"] or b["needs_grammar"],
                         "grammar_focus": "; ".join(filter(None, (a["grammar_focus"], b["grammar_focus"]))),
                         "flag": " ".join(filter(None, (a["flag"], b["flag"]))),
                         "flag_fields": sorted(set(a["flag_fields"]) | set(b["flag_fields"]))}]
        p = pieces[i] + pieces[i + 1]
        if len(p) > 1 and p[-2][0] == p[-1][0] and p[-2][2] == p[-1][1]:  # rejoin the cut card
            p = p[:-2] + [(p[-2][0], p[-2][1], p[-1][2])]
        merged = []
        for k, a_, b_ in p:
            if merged and merged[-1][0] == k and merged[-1][2] == a_:
                merged[-1] = (k, merged[-1][1], b_)
            else:
                merged.append((k, a_, b_))
        pieces[i:i + 2] = [merged]
        notes.append("short cut undone")
    specs = []
    for g, p in zip(got, pieces):
        text = "".join(piece_text(by_key[k]["hanzi"], a, b) for k, a, b in p)
        cnotes = []
        ws = [[x["w"], *dic.parse_choice(x["entry"], x["glosses"])]
              for x in g["words"] if CJK_RE.search(x["w"])]
        bad_picks = []  # left after the re-ask: shown with the default entry, and flagged
        if "".join(x[0] for x in ws) != cjk(text):
            if g["words"]:
                cnotes.append("words don't spell the card: default split")
                bad_picks.append("words don't spell the card")
            ws = default_words(text, dic)
        else:
            for word, e, gl in ws:
                cands = dic.candidates(word)
                if cands and word not in dic.cl.names and not (
                        0 <= e < len(cands) and gl and all(0 <= k < len(cands[e][1]) for k in gl)):
                    bad_picks.append(f"no valid dictionary pick for {word}")
                elif not cands and e != NAME_ENTRY and word not in dic.cl.names and dic.glued(word):
                    bad_picks.append(f"{word} isn't a dictionary word")
        english = g["english"].strip()
        if not english:
            english = " ".join(by_key[k].get("english", "") for k, _, _ in p).strip()
            cnotes.append("no English returned")
        specs.append({"pieces": [list(x) for x in p], "english": english, "words": ws,
                      "needs_grammar": bool(g["needs_grammar"]),
                      "grammar_focus": g["grammar_focus"].strip(),
                      "flag": "; ".join(filter(None, [g["flag"].strip(), *bad_picks])),
                      "flag_fields": sorted({f for f in g["flag_fields"] if f in FIELDS}
                                            | ({"words"} if bad_picks else set())),
                      "notes": cnotes, **({"failed": failed} if failed else {})})
    return specs, notes


def pick_problems(w, result, dic):
    """What doesn't make sense in a model answer for window w, as lines to
    send back to the model: text changed, words that don't spell a card, an
    entry letter or gloss number that doesn't exist, "" for a listed word,
    and an entry whose reading isn't the card's pinyin. [] if none. Code never
    corrects these itself; the window is asked again once (see main)."""
    got = result.get("cards") or []
    if not got or map_pieces([(key(c), c["hanzi"]) for c in w], [c["hanzi"] for c in got]) is None:
        return ["The cards' hanzi must be the window's text, in order and unchanged "
                "(only punctuation may differ)."]
    out, rows = [], []
    for n, g in enumerate(got, 1):
        ws = [x for x in g["words"] if CJK_RE.search(x["w"])]
        if "".join(x["w"] for x in ws) != cjk(g["hanzi"]):
            out.append(f"Card {n}: the words must spell the card's hanzi, in order.")
            rows = None
            continue
        for x in ws:
            cands = dic.candidates(x["w"])
            e = x["entry"].strip().upper()
            if not cands:
                if e == "NAME":
                    continue
                if dic.glued(x["w"]) and x["w"] not in dic.cl.names:
                    out.append(f"{x['w']}: not a dictionary word; split it into dictionary words "
                               "(their entries are listed below), or give entry \"NAME\" if it's a name "
                               "(a person, brand, place).")
                elif e:
                    out.append(f"{x['w']}: not in the dictionary, so entry must be \"\".")
                continue
            last = LETTERS[len(cands) - 1]
            if not e:
                listed = any(x["w"] == y["word"] for c in w for y in c["words"])
                out.append(f"{x['w']}: no entry chosen. Pick the entry (A-{last}) and gloss that fit here"
                           + ("" if listed else " (its entries are listed below)")
                           + "; if none fits, split it into smaller words, or keep \"\" if it"
                           " isn't a word here (a sound, a made-up name).")
                continue
            i = LETTERS.find(e[:1]) if len(e) == 1 else -1
            if not 0 <= i < len(cands):
                out.append(f"{x['w']}: there is no entry {e}; its entries are A-{last}.")
                continue
            n_gl = len(cands[i][1])
            if not x["glosses"] or any(not 1 <= k <= n_gl for k in x["glosses"]):
                out.append(f"{x['w']}: entry {e} has glosses 1-{n_gl}; you gave {x['glosses']}.")
                continue
            if rows is not None:
                rows.append(dic.word(x["w"], i, [k - 1 for k in x["glosses"]]))
    if rows and not out:
        pinyin = " ".join(c.get("pinyin", "") for c in w)
        for ch, card, entry in reading_mismatches(pinyin, rows):
            out.append(f"{ch}: the card's pinyin reads {card}, but the entry you chose reads {entry}. "
                       "Pick the entry meant; keep this one only if the card's pinyin is wrong.")
    return out


def reask_prompt(first_prompt, w, answer, problems, dic):
    """The first prompt, the answer, its problems, and the dictionary entries of
    words the answer introduced by re-segmenting (the first prompt listed only
    the given split's words, so the model had nothing to pick from)."""
    shown = {y["word"] for c in w for y in c["words"]}
    ans = [x["w"] for g in answer.get("cards") or [] for x in g["words"] if CJK_RE.search(x["w"])]
    new = [y for x in ans for y in ([x] if dic.candidates(x) else dic.glued(x)) if y not in shown]
    extra = (["", "Dictionary, words of your split:"] + [dic.describe(x) for x in dict.fromkeys(new)]
             if new else [])
    return "\n".join([first_prompt, "", "Your previous answer:", json.dumps(answer, ensure_ascii=False),
                      "", "It has these problems:", *[f"- {x}" for x in problems], *extra,
                      "", "Answer again for the whole window, fixing them."])


def cjk_sig(s):
    from cards import significant
    return significant(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dirs", type=Path, nargs="+")
    ap.add_argument("--backend", default=DEFAULT_BACKEND)
    ap.add_argument("--effort", default="low", help="reasoning effort (low|medium|high)")
    ap.add_argument("--sample", type=int, help="N random windows, synchronously, printed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--redo", action="store_true", help="resend windows already done")
    ap.add_argument("--dry-run", action="store_true", help="print the prompts only")
    ap.add_argument("--no-reask", action="store_true", help="don't re-ask windows whose picks fail the checks")
    ap.add_argument("--reask-backend", help="backend for re-asks (default: --backend)")
    ap.add_argument("--out", type=Path, help="with --sample: write results here, not to the videos")
    ap.add_argument("--keys", type=Path, help='JSON {video: [source start keys]}: only those windows '
                    '(a test: sent directly, not batched)')
    args = ap.parse_args()

    videos = {v.name: Video(v) for v in args.video_dirs}
    per_deck = {}  # each deck's prompt and dictionary (names list), from the video's folder
    for v in videos.values():
        d = deck_of(v.path.parent.parent)
        if d not in per_deck:
            names = DECK[d]["names"]
            per_deck[d] = (Dictionary(Classifier(load_names(names) if names else None)),
                           SYSTEM.format(source=SOURCE_TEXT["captions" if DECK[d]["captions"] else "mc"]))
        v.dic, v.system = per_deck[d]
    reqs = []
    # every window, not just pending ones: a resumed batch may hold results
    # for windows sent by an earlier run
    wins = {f"{name}|{key(w[0])}": w for name, v in videos.items() for w in v.windows}
    if args.keys:
        only = json.loads(args.keys.read_text())
        wins = {rid: w for rid, w in wins.items()
                if {key(c) for c in w} <= set(only.get(rid.split("|")[0], ()))}
    # an older answer whose picks fail the checks is re-asked, not resent
    early = {} if args.redo or args.no_reask else {r.id: r for r in reask_requests(videos, wins, args, {})}
    for name, v in videos.items():
        for w in v.pending(args.redo):
            rid = f"{name}|{key(w[0])}"
            if rid in wins and rid not in early:
                reqs.append(llm.Request(rid, v.system, prompt(v, w, v.dic), SCHEMA))
    n_windows = sum(len(v.windows) for v in videos.values())
    print(f"{len(reqs)} of {n_windows} windows to send", file=sys.stderr)
    if args.sample:
        reqs = random.Random(args.seed).sample(reqs, min(args.sample, len(reqs)))
    elif not args.dry_run:
        print(f"{len(early)} earlier answers asked again in the same run", file=sys.stderr)
        reqs += early.values()
    if args.dry_run:
        for _, system in per_deck.values():
            print(system)
        for r in reqs:
            print(f"--- {r.id}\n{r.user}")
        if not args.no_reask:
            reask(videos, wins, None, [1], args, {})
        return

    sample_out = {}
    attempt = [1]  # 2 while saving re-asked windows

    def save(results):
        touched = set()
        for rid, res in results.items():
            name, wid = rid.split("|")
            if rid not in wins:  # a video not given this time, or its windows changed
                print(f"  skipped result for {rid}: no such window now", flush=True)
                continue
            v = videos[name]
            w = wins[rid]
            try:
                specs, notes = check_window(w, res, v.dic, v.by_key)
            except Exception as e:  # noqa: BLE001 - one bad window must not lose the batch
                print(f"  {rid}: not saved ({type(e).__name__}: {e}); it stays pending", flush=True)
                continue
            prev = v.saved.get(wid) or {}
            resent = bool(prev.get("resent")) or (prev.get("keys") == [key(c) for c in w] and any(
                "text mismatch" in n for n in prev.get("notes", [])))
            entry = {"keys": [key(c) for c in w], "version": PROMPT_VERSION, **({"resent": True} if resent else {}),
                     "attempt": 2 if rid in early else attempt[0], "checks": CHECKS_VERSION,
                     "model": args.backend, "cards": specs, "notes": notes, "raw": res}
            if args.out:
                sample_out[rid] = entry
            else:
                v.saved[wid] = entry
                touched.add(name)
        for name in touched:
            v = videos[name]
            llm.write_json(v.path, v.saved, ensure_ascii=False, indent=1, sort_keys=True)
        if args.out:
            args.out.write_text(json.dumps(sample_out, ensure_ascii=False, indent=1, sort_keys=True))

    provider = args.backend.split(":")[0]
    backend = args.backend
    if (args.sample or args.keys) and provider == "claude-batch":
        backend = "claude:" + args.backend.split(":", 1)[1]  # a sample runs synchronously
    usage = llm.run(reqs, backend, save, effort=args.effort, jobs=args.jobs, verbose=bool(args.sample),
                    state=state_path("cleanup_batch.json"))
    if not args.no_reask:
        reask(videos, wins, save, attempt, args, sample_out)
    if args.sample and usage.calls:
        print(f"per window: {usage.input / usage.calls:.0f} in, {usage.output / usage.calls:.0f} out"
              + (f", ${usage.cost / usage.calls:.5f}" if usage.cost else "")
              + f"; {n_windows} windows in these videos")


def reask_requests(videos, wins, args, sample_out):
    """A request per saved first answer with problems (pick_problems)."""
    reqs = []
    for rid, w in wins.items():
        name, wid = rid.split("|")
        saved = (sample_out.get(rid) if args.out else None) or videos[name].saved.get(wid)
        if not saved or saved["keys"] != [key(c) for c in w]:
            continue
        if saved.get("attempt", 1) >= 2 and saved.get("checks", 1) >= CHECKS_VERSION:
            continue  # asked again already under these checks
        dic = videos[name].dic
        problems = pick_problems(w, saved["raw"], dic)
        if problems:
            reqs.append(llm.Request(rid, videos[name].system, reask_prompt(prompt(videos[name], w, dic), w,
                                                              saved["raw"], problems, dic), SCHEMA))
    return reqs


def reask(videos, wins, save, attempt, args, sample_out):
    """Ask each saved first answer with problems once more, with the problems
    listed. The second answer is saved whatever it holds: what still fails is
    fixed by finalize's defaults and flags, not asked again."""
    reqs = reask_requests(videos, wins, args, sample_out)
    print(f"{len(reqs)} windows to ask again", file=sys.stderr)
    if args.sample:
        reqs = random.Random(args.seed).sample(reqs, min(args.sample, len(reqs)))
    if args.dry_run:
        for r in reqs[:args.sample or 2]:
            print(f"--- re-ask {r.id}\n{r.user}")
        return
    if not reqs:
        return
    attempt[0] = 2
    backend = args.reask_backend or args.backend
    if (args.sample or args.keys) and backend.startswith("claude-batch:"):
        backend = "claude:" + backend.split(":", 1)[1]
    llm.run(reqs, backend, save, effort=args.effort, jobs=args.jobs, verbose=bool(args.sample),
            state=state_path("cleanup_reask.json"))
    attempt[0] = 1


if __name__ == "__main__":
    main()
