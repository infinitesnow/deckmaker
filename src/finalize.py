#!/usr/bin/env python3
"""Fold all per-video passes into videos/<source>/<id>/cards.json (read by
audio_check.py, grammar.py, and build_deck.py).

Deterministic assembly from:
  classified.json        filtered source cues
  passes/cleanup.json    raw Haiku window answers -> restructured specs
  passes/split_times.json  SenseVoice character-timestamp cut times (cached)
  passes/audio_check.json  Gemini audio fixes + Haiku recheck text
  passes/grammar.json    Sonnet grammar notes

Every card either checks out or gets card["fail"] (problems()) and is excluded
from the deck.

usage: finalize.py VIDEO_DIR... [--jobs N]
"""
import argparse
import difflib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from cards import build_window_specs, cjk, piece_text, significant, windows
from dictionary import dict_for, sentence_level
from paths import CJK_RE, cue_key, load_json, pass_path, write_json
from pinyin import fullwidth, generated_pinyin, pinyin_fits, reading_mismatches


def card_id(pieces):
    k, a, _ = pieces[0]
    base = k if a == 0 else f"{k}:{a}"
    return base if len(pieces) == 1 else f"{base}+{len(pieces) - 1}"


def has_real_reason(reason):
    """True when an audio_check reason is a concrete explanation (>=2 words)."""
    return len((reason or "").strip().split()) >= 2


# ---------------------------------------------------------------- cut times
class Cutter:
    """Time of a cut inside a source card, from SenseVoice character timestamps."""

    def __init__(self, vdir):
        self.vdir = Path(vdir)
        self.path = pass_path(self.vdir, "split_times.json")
        self.cache = load_json(self.path)
        self.rec = None

    def time(self, cue, offset):
        """-> (seconds, estimated?) for a cut after `offset` significant chars."""
        ck = f"{cue_key(cue)}:{offset}"
        if ck not in self.cache:
            self.cache[ck] = self._measure(cue, offset)
            write_json(self.path, self.cache, indent=1, sort_keys=True)
        t, est = self.cache[ck]
        return t, est

    def _measure(self, cue, offset):
        head = cjk(piece_text(cue["hanzi"], 0, offset))
        chars = cjk(cue["hanzi"])
        est = cue["start"] + (cue["end"] - cue["start"]) * len(head) / max(1, len(chars))
        try:
            import asr
            from build_deck import PAD_BEFORE
            if self.rec is None:
                self.rec = asr.make_recognizer(2)
            t0 = max(0, cue["start"] - PAD_BEFORE)
            clip = asr.load_audio(self.vdir / "audio.mka", t0, cue["end"] + 0.35)
            s = self.rec.create_stream()
            s.accept_waveform(asr.RATE, clip)
            self.rec.decode_stream(s)
            toks, times = s.result.tokens, s.result.timestamps
        except Exception:  # noqa: BLE001 - no model or audio: estimate
            return [round(est, 2), True]
        heard = [(i, t) for i, t in enumerate(toks) if CJK_RE.fullmatch(t)]
        m = difflib.SequenceMatcher(None, chars, "".join(t for _, t in heard), autojunk=False)
        pos = {}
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
    def __init__(self, dic):
        self.dic = dic

    def words(self, spec_words):
        return [self.dic.word(w, e, g) for w, e, g in spec_words]

    def video(self, vdir):
        vdir = Path(vdir)
        src = [c for c in load_json(vdir / "classified.json", []) if not c["skip"]]
        by_key = {cue_key(c): c for c in src}
        clean = load_json(pass_path(vdir, "cleanup.json"))
        audio = load_json(pass_path(vdir, "audio_check.json"))
        grammar = load_json(pass_path(vdir, "grammar.json"))
        asr = load_json(pass_path(vdir, "asr.json"))
        cutter = Cutter(vdir)

        out = []
        for w in windows(src):
            saved = clean.get(cue_key(w[0]))
            if saved and saved.get("keys") == [cue_key(c) for c in w]:
                if "raw" in saved:
                    specs, _ = build_window_specs(
                        w, saved["raw"], self.dic, by_key,
                        allow_blank_entry=saved.get("attempt", 1) >= 2,
                    )
                else:
                    specs = saved["cards"]
            else:
                specs = [{
                    "pieces": [[cue_key(c), 0, len(significant(c["hanzi"]))]],
                    "pinyin": c.get("pinyin", ""),
                    "english": c.get("english", ""),
                    "words": None,
                    "needs_grammar": False,
                    "grammar_focus": "",
                    "flag": "",
                    "flag_fields": [],
                    "notes": [],
                    "raw": True,
                } for c in w]
            for spec in specs:
                out.append(self.card(spec, by_key, cutter, asr, audio, grammar))
        return out

    def card(self, spec, by_key, cutter, asr, audio, grammar):
        pieces = [tuple(p) for p in spec["pieces"]]
        srcs = [by_key[k] for k, _, _ in pieces]
        cid = card_id(pieces)
        flags = {}
        texts = []
        start = end = None
        whole = True

        for (k, a, b), c in zip(pieces, srcs):
            n = len(significant(c["hanzi"]))
            texts.append(piece_text(c["hanzi"], a, b))
            if (a, b) != (0, n):
                whole = False
            if a == 0:
                s, est_s = c["start"], False
            else:
                s, est_s = cutter.time(c, a)
            if b == n:
                e, est_e = c["end"], False
            else:
                e, est_e = cutter.time(c, b)
            if est_s or est_e:
                flags["cut"] = "cut time estimated"
            start = s if start is None else start
            end = e

        hanzi = "".join(texts)
        pinyin = (spec.get("pinyin") or "").strip()
        if not pinyin:
            pinyin = (" ".join(c.get("pinyin", "") for c in srcs if c.get("pinyin"))
                      if whole else generated_pinyin(hanzi))
        english = spec["english"]
        words = (self.words(spec["words"]) if spec.get("words") is not None
                 else [dict(w, entry=-1, glosses=[]) for c in srcs for w in c["words"]])

        card = {
            "id": cid,
            "sources": [list(p) for p in pieces],
            "start": start,
            "end": end,
            "hanzi": hanzi,
            "pinyin": pinyin,
            "english": english,
            "merged": len(pieces) > 1,
            "split": not whole,
            "english_changed": english.strip() != " ".join(c.get("english", "") for c in srcs).strip(),
            "audio_ok": True,
            "notes": list(spec.get("notes", [])),
            "skip": None,
        }
        if spec.get("flag"):
            flags["model"] = spec["flag"]
        if spec.get("words") is not None:
            mism = reading_mismatches(pinyin, words)
            if mism:
                flags["reading"] = "; ".join(f"{ch}: card {p}, entry {e}" for ch, p, e in mism)
        card["flags"] = flags
        card["flag_fields"] = spec.get("flag_fields", [])
        card["needs_grammar"] = spec.get("needs_grammar", False)
        card["grammar_focus"] = spec.get("grammar_focus", "")
        card["heard"] = "".join(asr.get(k, "") for k, _, _ in pieces) if whole else ""

        fix = audio.get(cid)
        if fix:
            hanzi, pinyin, english, words = self.apply_audio(card, fix, hanzi, pinyin, english, words)
            card.update(hanzi=hanzi, pinyin=pinyin, english=english)
        card["words"] = words
        card["fail"] = "; ".join(self.problems(card, spec, fix)) or None
        card["level"], card["has_name"], learnable = sentence_level(words)
        if not learnable:
            card["skip"] = "nothing to learn"

        g = grammar.get(cid)
        if g and g.get("note") and g.get("hanzi") == card["hanzi"]:
            card["grammar"] = g["note"]
        return card

    def apply_audio(self, card, fix, hanzi, pinyin, english, words):
        """Apply Gemini audio_check + Haiku recheck overlays."""
        card["audio_check"] = {k: fix.get(k) for k in ("audio", "reason")}
        if fix.get("audio") == "mismatch":
            card["audio_ok"] = False
        if fix.get("fumbled"):
            card["audio_fixed"] = []
            return hanzi, pinyin, english, words

        new_h = fix.get("hanzi", "").strip()
        new_py = fullwidth(fix.get("pinyin", "").strip())
        wants_change = (bool(new_h) and new_h != hanzi) or (bool(new_py) and new_py != pinyin)
        if wants_change and not has_real_reason(fix.get("reason")):
            card["audio_bad_reason"] = True
            card["notes"].append("audio change without a concrete reason: not applied")
            card["audio_fixed"] = []
            return hanzi, pinyin, english, words

        applied = []
        if new_h and new_h != hanzi:
            if new_py and not pinyin_fits(new_h, new_py):
                card["notes"].append("audio: its pinyin doesn't fit its hanzi: not applied")
            else:
                card["hanzi_orig"] = hanzi
                hanzi = new_h
                applied.append("hanzi")
        if new_py and new_py != pinyin and pinyin_fits(hanzi, new_py):
            pinyin = new_py
            applied.append("pinyin")
        elif "hanzi" in applied and not pinyin_fits(hanzi, pinyin):
            pinyin = generated_pinyin(hanzi)

        text = fix.get("text")
        if text and text.get("hanzi") == hanzi:
            if "pinyin" not in applied and text.get("pinyin"):
                tpy = fullwidth(text["pinyin"].strip())
                if pinyin_fits(hanzi, tpy):
                    pinyin = tpy
            ws = [[w, e, g] for w, e, g in text.get("words", []) if CJK_RE.search(w)]
            if "".join(w for w, _, _ in ws) == cjk(hanzi):
                words = self.words(ws)
            elif "hanzi" in applied:
                words = self.dic.default_words(hanzi)
            if text.get("english"):
                english = text["english"]
            if "needs_grammar" in text:
                card["needs_grammar"] = bool(text["needs_grammar"])
                card["grammar_focus"] = text.get("grammar_focus", "")
            card["text_rechecked"] = True
            if text.get("problems") or text.get("flag"):
                card["notes"].append("after audio: " + "; ".join(text.get("problems") or [text["flag"]]))
        elif applied or reading_mismatches(pinyin, words) or "words" in card.get("flag_fields", ()):
            if "hanzi" in applied:
                words = self.dic.default_words(hanzi)
            card["needs_recheck"] = True
            card["notes"].append("after audio: English and words not rechecked yet")

        card["audio_fixed"] = applied
        return hanzi, pinyin, english, words

    @staticmethod
    def problems(card, spec, fix):
        """Why a card can't go into the deck; [] if it checks out."""
        out = []
        if spec.get("raw"):
            out.append("not cleaned up yet")
        if spec.get("failed"):
            out.append(spec["failed"])
        if "|" in card["hanzi"] or "|" in card["english"]:
            out.append("contains '|' (speaker-turn separator)")
        if fix and fix.get("fumbled"):
            out.append(f"the audio pass gave up: {fix.get('reason', '')}")
        if card.get("audio_bad_reason"):
            out.append("audio change without a reason")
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


def finalize_video(vdir):
    """Write videos/<source>/<id>/cards.json; -> summary line."""
    vdir = Path(vdir)
    cards = Finalizer(dict_for(vdir)).video(vdir)
    write_json(vdir / "cards.json", cards, ensure_ascii=False, indent=1)
    cnt = lambda f: sum(1 for c in cards if f(c))
    return (f"{vdir.name}: {len(cards)} cards, {cnt(lambda c: c['merged'])} merged, "
            f"{cnt(lambda c: c['split'])} split, {cnt(lambda c: c['flags'])} flagged, "
            f"{cnt(lambda c: c.get('fail'))} fail, {cnt(lambda c: c['needs_grammar'])} need grammar")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dirs", type=Path, nargs="+")
    ap.add_argument("--jobs", type=int, default=6, help="videos at once (~1 GB RAM each)")
    args = ap.parse_args()
    if args.jobs <= 1 or len(args.video_dirs) == 1:
        for vdir in args.video_dirs:
            print(finalize_video(vdir), flush=True)
        return
    with ProcessPoolExecutor(args.jobs) as pool:
        for line in pool.map(finalize_video, args.video_dirs):
            print(line, flush=True)


if __name__ == "__main__":
    sys.exit(main())
