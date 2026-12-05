#!/usr/bin/env python3
"""Final cards of a video -> videos/<id>/cards.json, read by build_deck.py.

Starts from the kept source cards (classified.json) and applies, in order:
  cleanup.json      sentences joined or cut, English, dictionary entries, flags
  audio_check.json  corrections made by listening to flagged cards (audio_check.py)
  grammar.json      grammar notes (grammar.py)
Windows not cleaned up yet pass through unchanged, so a half-done run still
builds. Each card keeps its sources: [[start key, a, b]] (cards.py).

Timing: a card starts where its first source card starts and ends where its
last one ends; where a card is cut inside a source card, the cut time comes
from the speech recognizer's character timestamps on that clip (asr.py's
model), cached in split_times.json; without a match it is estimated from the
character count and the card is flagged.

Flags (the cards audio_check.py listens to), in card["flags"]:
  model     the text pass's reason
  reading   a character's card pinyin differs from its chosen dictionary reading
  cut       a cut time was estimated
(no flag from the transcript: the text pass sees it and flags the card itself)

A card that doesn't check out at the end gets card["fail"] (Finalizer.problems)
and is left out of the deck: no fallback is kept.
The first review's 'partial'/'unclear' clip verdicts are kept in card["clip"]
as context for the audio pass, not as a flag: on their own they were mostly
neighbouring words at the clip edges.

usage: finalize.py VIDEO_DIR...   (each deck's names list: paths.DECK)
"""
import argparse
import json
import sys
from pathlib import Path

import jieba

from cards import (CJK_RE, Dictionary, cjk, generated_pinyin,
                   piece_text, reading_mismatches, significant, split_pinyin, windows)
from classify import UNKNOWN, Classifier, fullwidth, load_names
from qa import pinyin_fits
from paths import pass_path

ROOT = Path(__file__).resolve().parent.parent


def key(c):
    return f"{c['start']:.2f}"


def card_id(pieces, by_key):
    k, a, _ = pieces[0]
    base = k if a == 0 else f"{k}:{a}"
    return base if len(pieces) == 1 else f"{base}+{len(pieces) - 1}"


# ---------------------------------------------------------------- cut times
class Cutter:
    """Time of a cut inside a source card, from character timestamps."""

    def __init__(self, vdir):
        self.vdir = vdir
        self.path = pass_path(vdir, "split_times.json")
        self.cache = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.rec = None

    def time(self, cue, offset):
        """-> (seconds, estimated?) for a cut after `offset` significant chars."""
        ck = f"{key(cue)}:{offset}"
        if ck not in self.cache:
            self.cache[ck] = self._measure(cue, offset)
            self.path.write_text(json.dumps(self.cache, indent=1, sort_keys=True))
        t, est = self.cache[ck]
        return t, est

    def _measure(self, cue, offset):
        import difflib
        head = cjk(piece_text(cue["hanzi"], 0, offset))
        chars = cjk(cue["hanzi"])
        est = cue["start"] + (cue["end"] - cue["start"]) * len(head) / max(1, len(chars))
        try:
            import asr
            from build_deck import PAD_BEFORE
            if self.rec is None:
                self.rec = asr.make_recognizer(2)
            t0 = max(0, cue["start"] - PAD_BEFORE)
            # only the card's stretch: decoding a whole 40-minute track per video was the slow part
            clip = asr.load_audio(self.vdir / "audio.mka", t0, cue["end"] + 0.35)
            s = self.rec.create_stream()
            s.accept_waveform(asr.RATE, clip)
            self.rec.decode_stream(s)
            toks, times = s.result.tokens, s.result.timestamps
        except Exception:  # noqa: BLE001 - no model or audio: estimate
            return [round(est, 2), True]
        heard = [(i, t) for i, t in enumerate(toks) if CJK_RE.fullmatch(t)]
        m = difflib.SequenceMatcher(None, chars, "".join(t for _, t in heard), autojunk=False)
        pos = {}  # index in chars -> index in heard
        for blk in m.get_matching_blocks():
            for d in range(blk.size):
                pos[blk.a + d] = blk.b + d
        k = len(head)
        if k - 1 in pos and k in pos:
            t_end = times[heard[pos[k - 1]][0]]
            t_next = times[heard[pos[k]][0]]
            if t_next > t_end:
                return [round(t0 + (t_end + t_next) / 2 + 0.05, 2), False]
        return [round(est, 2), True]


# ---------------------------------------------------------------- assembly
class Finalizer:
    def __init__(self, names=None):
        self.cl = Classifier(names)
        self.dic = Dictionary(self.cl)

    def words(self, spec_words):
        return [self.dic.word(w, e, g) for w, e, g in spec_words]

    def default_words(self, text):
        return [self.dic.word(t, *self.dic.default(t)) for t in jieba.cut(text) if CJK_RE.search(t)]

    def level(self, words):
        levels = [w["level"] for w in words if not w["is_name"] or w["level"] > 0]
        has_unknown = any(lv == UNKNOWN for lv in levels)
        max_lv = max((lv for lv in levels if lv != UNKNOWN), default=0)
        return (UNKNOWN if has_unknown else max_lv,
                any(w["is_name"] and w["level"] == 0 for w in words), has_unknown or max_lv > 0)

    def video(self, vdir):
        src = [c for c in json.loads((vdir / "classified.json").read_text()) if not c["skip"]]
        by_key = {key(c): c for c in src}
        load = lambda n: json.loads(pass_path(vdir, n).read_text()) if pass_path(vdir, n).exists() else {}
        clean, audio, grammar, asr = (load("cleanup.json"), load("audio_check.json"),
                                      load("grammar.json"), load("asr.json"))
        cutter = Cutter(vdir)
        out = []
        for w in windows(src):
            saved = clean.get(key(w[0]))
            if saved and saved["keys"] == [key(c) for c in w]:
                specs = saved["cards"]
            else:  # not cleaned up yet: as it was
                specs = [{"pieces": [[key(c), 0, len(significant(c["hanzi"]))]], "english": c.get("english", ""),
                          "words": None, "needs_grammar": False, "grammar_focus": "", "flag": "",
                          "flag_fields": [], "notes": [], "raw": True} for c in w]
            for spec in specs:
                out.append(self.card(spec, by_key, cutter, asr, audio, grammar))
        return out

    def card(self, spec, by_key, cutter, asr, audio, grammar):
        pieces = [tuple(p) for p in spec["pieces"]]
        srcs = [by_key[k] for k, _, _ in pieces]
        cid = card_id(pieces, by_key)
        flags = {}
        texts, pinyins, ocr_pinyin = [], [], []
        start = end = None
        whole = True
        for (k, a, b), c in zip(pieces, srcs):
            n = len(significant(c["hanzi"]))
            text = piece_text(c["hanzi"], a, b)
            texts.append(text)
            if (a, b) == (0, n):
                pinyins.append(c["pinyin"])
                ocr_pinyin.append(c.get("pinyin_ocr", ""))
            else:
                whole = False
                k_head = len(cjk(piece_text(c["hanzi"], 0, a))) if a else len(cjk(text))
                cut = split_pinyin(c["hanzi"], c["pinyin"], k_head if a else len(cjk(text)))
                if cut and a == 0:
                    pinyins.append(cut[0])
                elif cut and b == n:
                    pinyins.append(cut[1])
                else:
                    pinyins.append(generated_pinyin(text))
            s = c["start"] if a == 0 else cutter.time(c, a)[0]
            e = c["end"] if b == n else cutter.time(c, b)[0]
            if (a and cutter.time(c, a)[1]) or (b < n and cutter.time(c, b)[1]):
                flags["cut"] = "cut time estimated"
            start = s if start is None else start
            end = e
        hanzi = "".join(texts)
        pinyin = " ".join(p for p in pinyins if p)
        english = spec["english"]
        words = (self.words(spec["words"]) if spec.get("words") is not None
                 else [dict(w, entry=-1, glosses=[]) for c in srcs for w in c["words"]])
        card = {"id": cid, "sources": [list(p) for p in pieces], "start": start, "end": end,
                "hanzi": hanzi, "pinyin": pinyin, "english": english,
                "merged": len(pieces) > 1, "split": not whole,
                "english_changed": english.strip() != " ".join(c.get("english", "") for c in srcs).strip(),
                "notes": list(spec.get("notes", [])), "skip": None}
        # the first review's results carried over
        if any("hanzi_ocr" in c for c in srcs):
            card["hanzi_ocr"] = "".join(c.get("hanzi_ocr", c["hanzi"]) for c in srcs)
        if any("pinyin_generated" in c for c in srcs):
            card["pinyin_generated"] = True
        audios = [c.get("review", {}).get("audio", "match") for c in srcs]
        card["review"] = {"audio": "mismatch" if "mismatch" in audios else "match"}
        if spec.get("flag"):
            flags["model"] = spec["flag"]
        mism = reading_mismatches(pinyin, words) if spec.get("words") is not None else []
        if mism:
            flags["reading"] = "; ".join(f"{ch}: card {p}, entry {e}" for ch, p, e in mism)
        heard = "".join(asr.get(k, "") for k, _, _ in pieces) if whole else ""
        clip = sorted(set(audios) & {"partial", "unclear"})
        if clip:
            card["clip"] = "/".join(clip)
        card["flags"] = flags
        card["flag_fields"] = spec.get("flag_fields", [])
        card["needs_grammar"] = spec.get("needs_grammar", False)
        card["grammar_focus"] = spec.get("grammar_focus", "")
        card["heard"] = heard

        fix = audio.get(cid)
        if fix:
            hanzi, pinyin, english, words = self.apply_audio(card, fix, hanzi, pinyin, english, words)
            card.update(hanzi=hanzi, pinyin=pinyin, english=english)
        card["words"] = words
        card["fail"] = "; ".join(self.problems(card, spec, fix)) or None
        card["level"], card["has_name"], learnable = self.level(words)
        if not learnable:
            card["skip"] = "nothing to learn"
        note = grammar.get(cid, {}).get("note", "")
        if note and grammar[cid].get("hanzi") == card["hanzi"]:
            card["grammar"] = note
        return card

    def problems(self, card, spec, fix):
        """Why the card can't go in the deck; [] if it checks out. Every card
        must be vouched for by a model (the text pass; the audio pass for the
        ones it flagged) and be consistent: pinyin fits the hanzi, the words
        spell it, each word's chosen entry reads as the pinyin (or is blank),
        English isn't empty."""
        out = []
        if spec.get("raw"):
            out.append("not cleaned up yet")
        if spec.get("failed"):
            out.append(spec["failed"])
        if fix and fix.get("fumbled"):
            out.append(f"the audio pass gave up: {fix.get('reason', '')}")
        if card["flags"] and not fix:
            out.append("flagged, not checked against the audio yet (" + ", ".join(card["flags"]) + ")")
        if card.get("needs_recheck"):
            out.append("English and words not redone after the audio pass")
        if not pinyin_fits(card["hanzi"], card["pinyin"]):
            out.append("pinyin doesn't fit the hanzi")
        if "".join(w["word"] for w in card["words"]) != cjk(card["hanzi"]):
            out.append("words don't spell the hanzi")
        elif mism := reading_mismatches(card["pinyin"], card["words"]):
            out.append("readings differ from the pinyin: " + ", ".join(f"{ch} {p}/{e}" for ch, p, e in mism))
        if not card["english"].strip():
            out.append("no English")
        return out

    def apply_audio(self, card, fix, hanzi, pinyin, english, words):
        """Corrections from the audio pass. The model decides what the clip
        says; code only checks the answer is well formed (its pinyin fits its
        hanzi). English and words then come from the text model's recheck of
        the card ("text"), when the hanzi or pinyin changed or a word's chosen
        reading still differs from the pinyin."""
        card["audio_check"] = {k: fix.get(k) for k in ("audio", "reason")}
        applied = []
        new = fix.get("hanzi", "").strip()
        new_py = fullwidth(fix.get("pinyin", "").strip())  # the card's punctuation, not ASCII
        if new and new != hanzi:
            if pinyin_fits(new, new_py or pinyin):
                card.setdefault("hanzi_ocr", hanzi)
                hanzi = new
                applied.append("hanzi")
            else:
                card["notes"].append("audio: its pinyin doesn't fit its hanzi: not applied")
        if new_py and new_py != pinyin and pinyin_fits(hanzi, new_py):
            pinyin = new_py
            applied.append("pinyin")
        elif "hanzi" in applied and not pinyin_fits(hanzi, pinyin):
            pinyin = generated_pinyin(hanzi)
        text = fix.get("text")
        if text and text["hanzi"] == hanzi and text["pinyin"] == pinyin:
            ws = [[w, e, g] for w, e, g in text["words"] if CJK_RE.search(w)]
            if "".join(w for w, _, _ in ws) == cjk(hanzi):
                words = self.words(ws)
            elif "hanzi" in applied:
                words = self.default_words(hanzi)
            english = text["english"] or english
            card["text_rechecked"] = True
            if text.get("problems") or text.get("flag"):
                card["notes"].append("after audio: " + "; ".join(text.get("problems") or [text["flag"]]))
        elif applied or reading_mismatches(pinyin, words) or "words" in card.get("flag_fields", ()):
            if "hanzi" in applied:
                words = self.default_words(hanzi)
            card["needs_recheck"] = True
            card["notes"].append("after audio: English and words not rechecked yet")
        if fix.get("audio") == "mismatch":
            card["review"] = {"audio": "mismatch"}
        card["audio_fixed"] = applied
        return hanzi, pinyin, english, words


_FINALIZERS = {}


def finalizer_for(vdir):
    """The Finalizer for the video's deck (its names list), one per deck."""
    from paths import DECK, deck_of
    d = deck_of(vdir)
    if d not in _FINALIZERS:
        names = DECK[d]["names"]
        _FINALIZERS[d] = Finalizer(load_names(names) if names else None)
    return _FINALIZERS[d]


def finalize_video(vdir):
    """Write videos/<id>/cards.json; -> its summary line."""
    cards = finalizer_for(vdir).video(vdir)
    (vdir / "cards.json").write_text(json.dumps(cards, ensure_ascii=False, indent=1))
    cnt = lambda f: sum(1 for c in cards if f(c))
    return (f"{vdir.name}: {len(cards)} cards, {cnt(lambda c: c['merged'])} merged, "
            f"{cnt(lambda c: c['split'])} split, {cnt(lambda c: c['flags'])} flagged, "
            f"{cnt(lambda c: c.get('fail'))} fail, {cnt(lambda c: c['needs_grammar'])} need grammar")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dirs", type=Path, nargs="+")
    ap.add_argument("--jobs", type=int, default=6, help="videos at once (about 1 GB of memory each)")
    args = ap.parse_args()
    if args.jobs <= 1 or len(args.video_dirs) == 1:
        for vdir in args.video_dirs:
            print(finalize_video(vdir), flush=True)
        return
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(args.jobs) as pool:  # each process loads its own dictionaries
        for line in pool.map(finalize_video, args.video_dirs):
            print(line, flush=True)


if __name__ == "__main__":
    sys.exit(main())
