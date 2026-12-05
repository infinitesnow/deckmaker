#!/usr/bin/env python3
"""Consistency check between a cue's OCR'd hanzi and its OCR'd pinyin line.

The pinyin line is printed on screen independently of the hanzi, so converting
the hanzi to toneless pinyin and comparing it with the toneless OCR pinyin flags
OCR errors in either line. Polyphones and erhua cause small, harmless mismatches.
"""
import difflib
import re
import unicodedata

from pypinyin import Style, lazy_pinyin

CJK_RE = re.compile(r"[一-鿿]")


def _letters(s):
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z]", "", s.replace("v", "u"))


def hanzi_as_pinyin(hanzi):
    """Toneless pinyin letters for the CJK characters; Latin text kept as is."""
    parts = []
    for tok in re.findall(r"[一-鿿]+|[A-Za-z]+", hanzi):
        if CJK_RE.match(tok):
            parts.extend(lazy_pinyin(tok, style=Style.NORMAL))
        else:
            parts.append(tok)
    return _letters("".join(parts))


def letters_similarity(a, b):
    """0..1 similarity of two pinyin strings, by toneless letters."""
    a, b = _letters(a), _letters(b)
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def pinyin_fits(hanzi, pinyin):
    """True if `pinyin` (tones and spacing ignored) reads `hanzi` syllable by
    syllable: each character with one of its dictionary readings (儿 also as
    erhua 'r'), Latin words as written, digit runs spelled out in any way.
    Catches dropped, extra or invented syllables."""
    from pypinyin import pinyin as py
    target = _letters(pinyin)
    tokens = re.findall(r"[一-鿿]|\d+|[A-Za-z]+", hanzi)
    reachable = {0}
    for tok in tokens:
        nxt = set()
        if tok.isdigit():  # any non-empty run of letters
            for p in reachable:
                nxt.update(range(p + 1, len(target) + 1))
        else:
            if CJK_RE.match(tok):
                options = {_letters(r) for r in py(tok, style=Style.NORMAL, heteronym=True)[0]}
                if tok == "儿":
                    options.add("r")
            else:
                options = {_letters(tok)}
            for p in reachable:
                for o in options:
                    if o and target.startswith(o, p):
                        nxt.add(p + len(o))
        reachable = nxt
        if not reachable:
            return False
    return len(target) in reachable


def pinyin_agreement(hanzi, pinyin_ocr):
    """0..1 similarity between hanzi (as pinyin) and the OCR'd pinyin line.
    None when there is no pinyin line to compare against."""
    a, b = hanzi_as_pinyin(hanzi), _letters(pinyin_ocr)
    if not b or not a:
        return None
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    scores = []
    for path in sys.argv[1:]:
        for c in json.loads(Path(path).read_text()):
            s = pinyin_agreement(c["hanzi"], c.get("pinyin_ocr", ""))
            scores.append((s, path, c))
    have = [s for s in scores if s[0] is not None]
    print(f"{len(scores)} cues, {len(have)} with a pinyin line")
    for t in (0.99, 0.95, 0.9, 0.8):
        print(f"  agreement >= {t}: {sum(s[0] >= t for s in have) / len(have):.1%}")
