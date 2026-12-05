"""Pinyin normalization, consistency checks, and syllable alignment.

Consolidates all pinyin helpers used across OCR detection, cue filtering,
LLM answer validation, and final card verification.
"""
import difflib
import re
import unicodedata

from pypinyin import Style, lazy_pinyin, pinyin as py

from paths import CJK_RE

# Conversational interjections/fillers: never gate a sentence's HSK level or
# reading mismatch checks (嗯 ń/en/ng, 呃欸呐耶嘘啾汪 seen in Peppa).
INTERJECTIONS = set("嗯哦哈喽呀啦哟嘛诶唉哇嘿呵嗨哎呗咯噢喔嘞哩咦嘻呦呃欸呐耶嘘啾汪")

# Subtitle fonts and some VTT tracks write 3rd tone as breve (ă) instead of caron (ǎ).
BREVE_TO_CARON = str.maketrans("ăĕĭŏŭĂĔĬŎŬ", "ǎěǐǒǔǍĚǏǑǓ")

TONE_MARKS = {"a": "āáǎà", "e": "ēéěè", "i": "īíǐì", "o": "ōóǒò", "u": "ūúǔù", "ü": "ǖǘǚǜ"}
_TONED = {m: (base, t) for base, marks in TONE_MARKS.items() for t, m in enumerate(marks, 1)}

# Colloquial readings written in caption/model pinyin (这个 zhèige, 那 nèi, 哪 něi).
SPOKEN_VARIANTS = [{"zhei", "zhe"}, {"nei", "na"}, {"nei", "nai"}, {"na", "nai"}]

_SYLLABLES = None


def numeric_to_marks(pron):
    """CC-CEDICT 'Bei3 jing1' / 'nu:3 er2' -> 'běijīng' / 'nǚ'ér' (one word, lowercased)."""
    out = []
    for i, syl in enumerate(pron.lower().replace("u:", "ü").split()):
        m = re.fullmatch(r"([a-zü]+)([1-5])", syl)
        if not m:  # letters, 'xx5', '·' etc.: as written
            out.append(syl)
            continue
        letters, tone = m.group(1), int(m.group(2))
        if tone < 5:
            pos = (letters.find("a") if "a" in letters else letters.find("e") if "e" in letters
                   else letters.find("o") if "ou" in letters
                   else max(letters.rfind(v) for v in "iouü"))
            if pos >= 0:
                letters = letters[:pos] + TONE_MARKS[letters[pos]][tone - 1] + letters[pos + 1:]
        if i and letters[:1] in "aeoāáǎàēéěèōóǒò":
            letters = "'" + letters
        out.append(letters)
    return "".join(out)


def word_pinyin(word):
    return "".join(s[0] for s in py(word, style=Style.TONE))


def generated_pinyin(text):
    return " ".join(lazy_pinyin(text, style=Style.TONE)) if text else ""


def fullwidth(pinyin):
    """ASCII sentence punctuation -> full-width, like generated pinyin ('...' kept)."""
    pinyin = pinyin.translate(str.maketrans(",?!:;", "，？！：；"))
    return re.sub(r"(?<!\.)\.(?!\.)", "。", pinyin)


# ---------------------------------------------------------------- consistency
def _letters(s):
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z]", "", s.replace("v", "u"))


def hanzi_as_pinyin(hanzi):
    """Toneless pinyin letters for CJK characters; Latin text kept as is."""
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


def pinyin_agreement(hanzi, pinyin_ocr):
    """0..1 similarity between hanzi (as pinyin) and an OCR/caption pinyin line.
    None when there is no pinyin line to compare against."""
    a, b = hanzi_as_pinyin(hanzi), _letters(pinyin_ocr)
    if not b or not a:
        return None
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def pinyin_fits(hanzi, pinyin):
    """True if `pinyin` (tones and spacing ignored) reads `hanzi` syllable by
    syllable: each character with one of its dictionary readings (儿 also as
    erhua 'r'), Latin words as written, digit runs spelled out in any way.
    Catches dropped, extra or invented syllables."""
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


# ---------------------------------------------------------------- alignment
def syllable_set():
    global _SYLLABLES
    if _SYLLABLES is None:
        from pypinyin.constants import PINYIN_DICT
        s = set()
        for readings in PINYIN_DICT.values():
            for r in readings.split(","):
                plain, _ = plain_tone(r)
                if plain:
                    s.add(plain)
        s.update({"r", "n", "ng", "m", "hm", "hng"})
        _SYLLABLES = s
    return _SYLLABLES


def plain_tone(syl):
    """'zhuàng' -> ('zhuang', 4); neutral -> 5; 'lǚ' -> ('lü', 3)."""
    tone, out = 5, []
    for c in unicodedata.normalize("NFC", syl.lower()):
        if c in _TONED:
            b, tone = _TONED[c]
            out.append(b)
        elif c == "v":
            out.append("ü")
        elif c.isalpha():
            out.append(c)
    return "".join(out), tone


def syllables(pinyin):
    """Split a pinyin line into syllables: [(start, end, plain, tone)] with
    character spans into `pinyin`. Non-pinyin tokens (English words) are skipped."""
    sylls = syllable_set()
    out = []
    for m in re.finditer(r"[A-Za-zÀ-ɏǜ-ͯ]+", unicodedata.normalize("NFC", pinyin)):
        tok, base = m.group(), m.start()
        plain = [plain_tone(c)[0] for c in tok]
        n = len(tok)
        best = [None] * (n + 1)
        best[0] = []
        for i in range(n):
            if best[i] is None:
                continue
            for j in range(min(n, i + 6), i, -1):
                if "".join(plain[i:j]) in sylls:
                    cand = best[i] + [(i, j)]
                    if best[j] is None or len(cand) < len(best[j]):
                        best[j] = cand
        if best[n] is None:
            continue
        for i, j in best[n]:
            p, t = plain_tone(tok[i:j])
            out.append((base + i, base + j, p, t))
    return out


def align(hanzi, pinyin):
    """-> [(char, syllable or None)] for each CJK char of `hanzi`, or None when
    syllables can't be lined up (a 儿 without its own syllable is erhua)."""
    chars = CJK_RE.findall(hanzi)
    sylls = syllables(pinyin)
    out, j = [], 0
    for i, c in enumerate(chars):
        if c == "儿" and i and (j >= len(sylls) or sylls[j][2] not in ("er", "r")):
            out.append((c, None))
            continue
        if j >= len(sylls):
            return None
        out.append((c, sylls[j]))
        j += 1
    return out if j == len(sylls) else None


def reading_mismatches(card_pinyin, words):
    """Characters whose syllable in `card_pinyin` differs from the reading of
    the chosen dictionary entry: [(char, card, entry)]. Tones are compared
    only when both are full tones (neutral tone and 一/不 sandhi are fine)."""
    hanzi = "".join(w["word"] for w in words)
    al = align(hanzi, card_pinyin)
    if al is None:
        return []
    out, i = [], 0
    for w in words:
        n = len(CJK_RE.findall(w["word"]))
        own = syllables(w["pinyin"])
        mine = al[i:i + n]
        i += n
        if (w.get("entry", -1) < 0 or len(own) != sum(1 for _, s in mine if s)
                or all(c in INTERJECTIONS for c in w["word"])):
            continue
        k = 0
        for c, s in mine:
            if s is None:
                continue
            e = own[k]
            k += 1
            same_letters = s[2] == e[2] or {s[2], e[2]} in SPOKEN_VARIANTS
            same_tone = s[3] == e[3] or 5 in (s[3], e[3]) or c in "一不"
            if not (same_letters and same_tone):
                out.append((c, card_pinyin[s[0]:s[1]], w["pinyin"]))
    return out
