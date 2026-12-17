#!/usr/bin/env python3
"""Windowing, validation, and deterministic assembly -> videos/<source>/<id>/cards.json.

Folds cues.json + passes/{cleanup,audio_check,grammar,asr,split_times}.json
directly into cards.json (no intermediate classified.json or spec layer).
Every card either checks out or gets card["fail"] and is dropped from the deck.

usage: finalize.py VIDEO_DIR... [--jobs N]
"""
import argparse
import difflib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from dictionary import LETTERS, MAX_PICKED_GLOSSES, dict_for, sentence_level, source_cues
from paths import CJK_RE, cue_key, load_json, pass_path, write_json
from pinyin import fullwidth, generated_pinyin, pinyin_fits, reading_mismatches

SENTENCE_END = "。！？!?…"
FLAG_FIELDS = ["hanzi", "pinyin", "english", "words", "boundary"]


# ---------------------------------------------------------------- text & windows
def significant(s):
    return [c for c in s if CJK_RE.match(c) or (c.isalnum() and c.isascii())]


def cjk(s):
    return "".join(CJK_RE.findall(s))


def piece_text(hanzi, a, b):
    """Raw text of significant-character offsets a..b of `hanzi`, including
    leading punctuation at a == 0 and trailing punctuation. Trims a trailing
    '|' at internal split boundaries."""
    pos = [i for i, c in enumerate(hanzi) if CJK_RE.match(c) or (c.isalnum() and c.isascii())]
    if a >= len(pos):
        return ""
    start = 0 if a == 0 else pos[a]
    text = hanzi[start:(pos[b] if b < len(pos) else len(hanzi))].strip()
    return text.rstrip("| ").rstrip() if b < len(pos) else text


def windows(cards, target=6, hard_max=12, pause=1.0, scene=3.0):
    """Split source cues into independent windows of ~`target` cards."""
    out, cur = [], []
    for i, c in enumerate(cards):
        cur.append(c)
        nxt = cards[i + 1] if i + 1 < len(cards) else None
        gap = (nxt["start"] - c["end"]) if nxt else 99
        ends = c["hanzi"].strip()[-1:] in SENTENCE_END
        if (gap >= scene or len(cur) >= hard_max
                or (len(cur) >= target and (ends or gap >= pause))):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def map_pieces(sources, texts):
    """Map final card texts onto source cues [(key, hanzi)] -> [[(key, a, b)]],
    or None if significant characters don't match in order."""
    stream = [(si, k) for si, (_, h) in enumerate(sources) for k in range(len(significant(h)))]
    if "".join("".join(significant(t)) for t in texts) != "".join("".join(significant(h)) for _, h in sources):
        return None
    out, pos = [], 0
    for t in texts:
        n = len(significant(t))
        if n == 0:
            return None
        pieces = []
        for si, k in stream[pos:pos + n]:
            if pieces and pieces[-1][0] == si:
                pieces[-1][2] = k + 1
            else:
                pieces.append([si, k, k + 1])
        pos += n
        out.append([(sources[si][0], a, b) for si, a, b in pieces])
    return out


def card_id(pieces):
    k, a, _ = pieces[0]
    base = k if a == 0 else f"{k}:{a}"
    return base if len(pieces) == 1 else f"{base}+{len(pieces) - 1}"


# ---------------------------------------------------------------- model validation
def _check_words(ws, dic, listed_words=None, allow_blank=False):
    """Validate [{w, entry, glosses}] -> (problems, breakdown_rows)."""
    problems, rows = [], []
    for x in ws:
        w = x["w"]
        e = (x.get("entry") or "").strip().upper()
        gl = x.get("glosses") or []
        if e == "NAME" or w in dic.names:
            rows.append(dic.word(w, "NAME" if e == "NAME" else "", []))
            continue
        cands = dic.candidates(w)
        if not cands:
            if dic.glued(w):
                problems.append(f'{w}: not a dictionary word; split it or use entry "NAME" if it\'s a name.')
            elif e:
                problems.append(f'{w}: not in the dictionary, so entry must be "".')
            rows.append(dic.word(w, "", []))
            continue
        last = LETTERS[len(cands) - 1]
        if not e:
            if not allow_blank:
                hint = "" if (listed_words is None or w in listed_words) else " (entries listed below)"
                problems.append(f'{w}: no entry chosen. Pick A-{last}{hint}, split it, use "NAME", or keep "" if none fits.')
            rows.append(dic.word(w, "", []))
            continue
        idx = LETTERS.index(e) if len(e) == 1 and e in LETTERS else -1
        if not (0 <= idx < len(cands)):
            problems.append(f"{w}: there is no entry {e}; entries are A-{last}.")
            rows.append(dic.word(w))
            continue
        n_gl = len(cands[idx][1])
        if not gl or any(not 1 <= k <= n_gl for k in gl):
            problems.append(f"{w}: entry {e} has glosses 1-{n_gl}; you gave {gl}.")
        elif len(gl) > MAX_PICKED_GLOSSES:
            problems.append(f"{w}: picked {len(gl)} glosses; pick only the 1-2 senses that fit this card.")
        rows.append(dic.word(w, e, gl))
    return problems, rows


MIN_SPLIT_CJK = 4


def pick_problems(w, result, dic, single_card=False):
    """Problems in a raw Haiku window answer (for the single re-ask); [] if clean."""
    got = result.get("cards") or []
    if single_card and len(got) != 1:
        return ["Return exactly 1 card with the given hanzi unchanged."]
    sources = [(cue_key(c), c["hanzi"]) for c in w]
    by_key = {cue_key(c): c for c in w}
    pieces_list = map_pieces(sources, [c["hanzi"] for c in got]) if got else None
    if pieces_list is None:
        return ["The cards' hanzi must be the window's text, in order and unchanged (only punctuation may differ)."]
    listed = {y["word"] for c in w for y in c.get("words", [])}
    out = []
    for n, (g, pieces) in enumerate(zip(got, pieces_list), 1):
        rebuilt = "".join(piece_text(by_key[k]["hanzi"], a, b) for k, a, b in pieces)
        hanzi, english = g["hanzi"], g.get("english", "").strip()
        py = fullwidth(g.get("pinyin", "").strip())
        if "|" in rebuilt or "|" in hanzi or "|" in english:
            out.append(f"Card {n}: contains '|', a speaker-turn separator. Split the card at '|' or remove it.")
        for k, a, b in pieces:
            src_h = by_key[k]["hanzi"]
            n_sig = len(significant(src_h))
            if (a > 0 or b < n_sig) and len(cjk(piece_text(src_h, a, b))) < MIN_SPLIT_CJK:
                out.append(f"Card {n}: splitting a cue left a fragment under {MIN_SPLIT_CJK} characters; keep it joined.")
                break
        if not english:
            out.append(f"Card {n}: english must not be empty.")
        if not py:
            out.append(f"Card {n}: pinyin must not be empty.")
        elif not pinyin_fits(rebuilt, py):
            out.append(f"Card {n}: pinyin {py!r} doesn't read the hanzi syllable by syllable.")
        ws = [x for x in g.get("words", []) if CJK_RE.search(x["w"])]
        if "".join(x["w"] for x in ws) != cjk(rebuilt):
            out.append(f"Card {n}: the words must spell the card's hanzi, in order.")
            continue
        wprobs, rows = _check_words(ws, dic, listed)
        out.extend(wprobs)
        if not wprobs and py and pinyin_fits(rebuilt, py):
            for ch, card_s, entry_s in reading_mismatches(py, rows, rebuilt):
                out.append(f"Card {n} ({ch}): pinyin reads {card_s}, but chosen entry reads {entry_s}.")
    return out


# ---------------------------------------------------------------- cut times
class Cutter:
    """Cut timestamp inside a split source cue, via SenseVoice character timestamps."""

    def __init__(self, vdir):
        self.vdir = Path(vdir)
        self.path = pass_path(self.vdir, "split_times.json")
        self.cache = load_json(self.path)
        self.rec = None

    def time(self, cue, offset):
        ck = f"{cue_key(cue)}:{offset}"
        if ck not in self.cache:
            self.cache[ck] = self._measure(cue, offset)
            write_json(self.path, self.cache, indent=1, sort_keys=True)
        return self.cache[ck]

    def _measure(self, cue, offset):
        head, chars = cjk(piece_text(cue["hanzi"], 0, offset)), cjk(cue["hanzi"])
        est = cue["start"] + (cue["end"] - cue["start"]) * len(head) / max(1, len(chars))
        try:
            import asr
            from build_deck import PAD_BEFORE
            if self.rec is None:
                self.rec = asr.make_recognizer(2)
            t0 = max(0, cue["start"] - PAD_BEFORE)
            s = self.rec.create_stream()
            s.accept_waveform(asr.RATE, asr.load_audio(self.vdir / "audio.mka", t0, cue["end"] + 0.35))
            self.rec.decode_stream(s)
            toks, times = s.result.tokens, s.result.timestamps
        except Exception:  # noqa: BLE001 - no model or audio: estimate
            return [round(est, 2), True]
        heard = [(i, t) for i, t in enumerate(toks) if CJK_RE.fullmatch(t)]
        m = difflib.SequenceMatcher(None, chars, "".join(t for _, t in heard), autojunk=False)
        pos = {blk.a + d: blk.b + d for blk in m.get_matching_blocks() for d in range(blk.size)}
        k = len(head)
        if k - 1 in pos and k in pos:
            t_end, t_next = times[heard[pos[k - 1]][0]], times[heard[pos[k]][0]]
            if t_next > t_end:
                return [round(t0 + (t_end + t_next) / 2 + 0.05, 2), False]
        return [round(est, 2), True]


# ---------------------------------------------------------------- assembly
class Finalizer:
    def __init__(self, dic):
        self.dic = dic

    def video(self, vdir):
        vdir = Path(vdir)
        src = source_cues(vdir, self.dic)
        by_key = {cue_key(c): c for c in src}
        clean = load_json(pass_path(vdir, "cleanup.json"))
        decision = load_json(pass_path(vdir, "decision.json"))
        audio = load_json(pass_path(vdir, "audio_check.json"))
        grammar = load_json(pass_path(vdir, "grammar.json"))
        asr = load_json(pass_path(vdir, "asr.json"))
        cutter = Cutter(vdir)

        out = []
        for w in windows(src):
            saved = clean.get(cue_key(w[0]))
            if saved and saved.get("keys") == [cue_key(c) for c in w] and "raw" in saved:
                raw_cards = saved["raw"].get("cards") or []
                pieces = map_pieces([(cue_key(c), c["hanzi"]) for c in w], [c["hanzi"] for c in raw_cards])
                allow_blank = saved.get("attempt", 1) >= 2
                if pieces is None:
                    for c in w:
                        out.append(self._build_card(
                            [(cue_key(c), 0, len(significant(c["hanzi"])))], {}, by_key,
                            cutter, asr, decision, audio, grammar, failed="the text model kept changing the text"))
                else:
                    for g, p in zip(raw_cards, pieces):
                        out.append(self._build_card(p, g, by_key, cutter, asr, decision, audio, grammar,
                                                    allow_blank=allow_blank))
            else:
                for c in w:
                    out.append(self._build_card(
                        [(cue_key(c), 0, len(significant(c["hanzi"])))], {}, by_key,
                        cutter, asr, decision, audio, grammar, failed="not cleaned up yet"))
        return out

    def _build_card(self, pieces, g, by_key, cutter, asr, decision, audio, grammar, *,
                    allow_blank=False, failed=""):
        srcs = [by_key[k] for k, _, _ in pieces]
        cid = card_id(pieces)
        flags, texts = {}, []
        start = end = None
        whole = True
        short_split = False
        for (k, a, b), c in zip(pieces, srcs):
            n = len(significant(c["hanzi"]))
            pt = piece_text(c["hanzi"], a, b)
            texts.append(pt)
            if (a, b) != (0, n):
                whole = False
                if len(cjk(pt)) < MIN_SPLIT_CJK:
                    short_split = True
            s, est_s = (c["start"], False) if a == 0 else cutter.time(c, a)
            e, est_e = (c["end"], False) if b == n else cutter.time(c, b)
            if est_s or est_e:
                flags["cut"] = "cut time estimated"
            start = s if start is None else start
            end = e

        hanzi = "".join(texts)
        pinyin = fullwidth(g.get("pinyin", "").strip()) or generated_pinyin(hanzi)
        english = g.get("english", "").strip() or " ".join(c.get("english", "") for c in srcs).strip()

        ws = [x for x in g.get("words", []) if CJK_RE.search(x["w"])]
        bad_picks = []
        if ws and "".join(x["w"] for x in ws) == cjk(hanzi):
            bad_picks, words = _check_words(ws, self.dic, allow_blank=allow_blank)
        else:
            words = self.dic.default_words(hanzi)
            if ws:
                bad_picks = ["words don't spell the card"]

        if g.get("flag") or bad_picks:
            flags["model"] = "; ".join(filter(None, [g.get("flag", "").strip(), *bad_picks]))
        if not failed:
            if mism := reading_mismatches(pinyin, words, hanzi):
                flags["reading"] = "; ".join(f"{ch}: card {p}, entry {e}" for ch, p, e in mism)

        flag_fields = sorted({f for f in g.get("flag_fields", []) if f in FLAG_FIELDS}
                             | ({"words"} if bad_picks else set()))
        card = {
            "id": cid, "sources": [list(p) for p in pieces], "start": start, "end": end,
            "hanzi": hanzi, "pinyin": pinyin, "english": english, "words": words,
            "merged": len(pieces) > 1, "split": not whole,
            "short_split": short_split,
            "english_changed": english != " ".join(c.get("english", "") for c in srcs).strip(),
            "audio_ok": True, "flags": flags, "flag_fields": flag_fields,
            "needs_grammar": bool(g.get("needs_grammar")),
            "grammar_focus": g.get("grammar_focus", "").strip(),
            "heard": "".join(asr.get(k, "") for k, _, _ in pieces) if whole else "",
            "skip": None,
        }

        dec = decision.get(cid)
        if dec and dec.get("hanzi") == card["hanzi"]:
            card["decision"] = {k: dec[k] for k in ("audio_prob", "grammar_prob", "junk_prob") if k in dec}
            card["needs_grammar"] = bool(dec.get("needs_grammar"))
            if "needs_audio_check" in dec:
                # Replace Haiku's freeform flag with Gemini Decision 2 (keep structural bad_picks)
                if not bad_picks:
                    card["flags"].pop("model", None)
                if dec["needs_audio_check"]:
                    card["flags"]["decision"] = f"audio check prob {dec.get('audio_prob', 0.0):.2f}"
            if dec.get("is_junk"):
                card["skip"] = "decision: boilerplate/unlearnable"

        fix = audio.get(cid)
        if fix and fix.get("input_hanzi") not in (None, card["hanzi"]):
            fix = None  # stale audio_check for a different merge/split
        if fix:
            self.apply_audio(card, fix)
        card["fail"] = "; ".join(self.problems(card, fix, failed)) or None
        card["level"], card["has_name"], learnable = sentence_level(card["words"])
        if not learnable and not card["skip"]:
            card["skip"] = "nothing to learn"
        gram = grammar.get(cid)
        if gram and gram.get("note") and gram.get("hanzi") == card["hanzi"]:
            card["grammar"] = gram["note"]
        return card

    def apply_audio(self, card, fix):
        """Apply Gemini audio_check + Haiku recheck overlays in place."""
        card["audio_check"] = {k: fix.get(k) for k in ("audio", "reason")}
        if fix.get("audio") == "mismatch":
            card["audio_ok"] = False
        if fix.get("fumbled"):
            card["audio_fixed"] = []
            return

        hanzi, pinyin = card["hanzi"], card["pinyin"]
        new_h = fix.get("hanzi", "").strip()
        new_py = fullwidth(fix.get("pinyin", "").strip())
        wants_change = (bool(new_h) and new_h != hanzi) or (bool(new_py) and new_py != pinyin)
        if wants_change and (fix.get("reason") or "").strip().lower() in ("", "ok"):
            card["audio_bad_reason"] = True
            card["audio_fixed"] = []
            return

        applied = []
        if new_h and new_h != hanzi:
            if new_py and not pinyin_fits(new_h, new_py):
                card["audio_bad_fix"] = True
                card["audio_fixed"] = []
                return
            card["hanzi_orig"] = hanzi
            hanzi = new_h
            applied.append("hanzi")
        if new_py and new_py != pinyin:
            if pinyin_fits(hanzi, new_py):
                pinyin = new_py
                applied.append("pinyin")
            else:
                card["audio_bad_fix"] = True
                card["audio_fixed"] = applied
                return
        elif "hanzi" in applied and not pinyin_fits(hanzi, pinyin):
            pinyin = generated_pinyin(hanzi)

        card["hanzi"], card["pinyin"], card["audio_fixed"] = hanzi, pinyin, applied
        text = fix.get("text")
        if text and text.get("hanzi") == hanzi:
            if "pinyin" not in applied and text.get("pinyin"):
                tpy = fullwidth(text["pinyin"].strip())
                if pinyin_fits(hanzi, tpy):
                    card["pinyin"] = tpy
            ws = [x for x in text.get("words", []) if CJK_RE.search(x["w"])]
            if "".join(x["w"] for x in ws) == cjk(hanzi):
                _, card["words"] = _check_words(ws, self.dic, allow_blank=True)
            elif "hanzi" in applied:
                card["words"] = self.dic.default_words(hanzi)
            if text.get("english"):
                card["english"] = text["english"]
            if "needs_grammar" in text:
                card["needs_grammar"] = bool(text["needs_grammar"])
                card["grammar_focus"] = text.get("grammar_focus", "")
        elif applied or reading_mismatches(pinyin, card["words"], hanzi) or "words" in card.get("flag_fields", ()):
            if "hanzi" in applied:
                card["words"] = self.dic.default_words(hanzi)
            card["needs_recheck"] = True

    @staticmethod
    def problems(card, fix=None, failed=""):
        out = []
        if failed:
            out.append(failed)
        if card.get("short_split"):
            out.append(f"split left a fragment under {MIN_SPLIT_CJK} characters")
        if "|" in card["hanzi"] or "|" in card["english"]:
            out.append("contains '|' (speaker-turn separator)")
        if fix and fix.get("fumbled"):
            out.append(f"the audio pass gave up: {fix.get('reason', '')}")
        if card.get("audio_bad_reason"):
            out.append("audio change without a reason")
        if card.get("audio_bad_fix"):
            out.append("audio fix pinyin doesn't fit hanzi")
        if card["flags"] and not fix:
            out.append("flagged, not checked against the audio yet (" + ", ".join(card["flags"]) + ")")
        if card.get("needs_recheck"):
            out.append("English and words not redone after the audio pass")
        if not pinyin_fits(card["hanzi"], card["pinyin"]):
            out.append("pinyin doesn't fit the hanzi")
        if "".join(w["word"] for w in card["words"]) != cjk(card["hanzi"]):
            out.append("words don't spell the hanzi")
        elif mism := reading_mismatches(card["pinyin"], card["words"], card["hanzi"]):
            out.append("readings differ from the pinyin: " + ", ".join(f"{ch} {p}/{e}" for ch, p, e in mism))
        if not card["english"].strip():
            out.append("no English")
        return out


def finalize_video(vdir):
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
    ap.add_argument("--jobs", type=int, default=6)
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
