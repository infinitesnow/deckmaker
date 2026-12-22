"""Pinyin normalization, consistency checks, and syllable alignment."""
import difflib
import re
import unicodedata

from pypinyin import Style, lazy_pinyin, pinyin as py

from paths import CJK_RE

INTERJECTIONS = set("嗯哦哈喽呀啦哟嘛诶唉哇嘿呵嗨哎呗咯噢喔嘞哩咦嘻呦呃欸呐耶嘘啾汪")
BREVE_TO_CARON = str.maketrans("ăĕĭŏŭĂĔĬŎŬ", "ǎěǐǒǔǍĚǏǑǓ")
TONE_MARKS = {"a": "āáǎà", "e": "ēéěè", "i": "īíǐì", "o": "ōóǒò", "u": "ūúǔù", "ü": "ǖǘǚǜ"}
_TONED = {m: (b, t) for b, ms in TONE_MARKS.items() for t, m in enumerate(ms, 1)}
SPOKEN_VARIANTS = [{"zhei", "zhe"}, {"nei", "na"}, {"nei", "nai"}, {"na", "nai"}]
_SYLLABLES = None

# Conservative traditional->simplified fixes for texts converted from Traditional Chinese
# (leaves ambiguous characters like 沈/宁 untouched).
_TRAD_CHAR = str.maketrans("麽後牠夥於屍紮扞", "么后它伙于尸扎捍")
_CJK_OR_PUNCT = r"[\u4e00-\u9fff，。！？；：、“”‘’（）《》【】—…]"
_OPEN_PUNCT = set("“‘「『（【《([")
_CLOSE_PUNCT = set("，。！？；：、…”’」』）】》—.,?!:;)]")


def numeric_to_marks(pron):
    """CC-CEDICT 'Bei3 jing1' / 'nu:3 er2' -> 'běijīng' / 'nǚ'ér'."""
    out = []
    for i, syl in enumerate(pron.lower().replace("u:", "ü").split()):
        m = re.fullmatch(r"([a-zü]+)([1-5])", syl)
        if not m:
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
    """ASCII sentence punctuation -> full-width ('...', URLs, and decimals kept)."""
    pinyin = pinyin.translate(str.maketrans(",?!:;", "，？！：；"))
    return re.sub(r"(?<!\.)\.(?![A-Za-z0-9.])", "。", pinyin)


def normalize_text(s):
    """Normalize conservative Traditional variants and stray whitespace around CJK/punct."""
    s = s.translate(_TRAD_CHAR)
    s = re.sub(r"乾(?!坤|隆)", "干", s)
    s = s.replace("藉着", "借着").replace("彷佛", "仿佛")
    s = re.sub(rf"(?<={_CJK_OR_PUNCT})\s+(?={_CJK_OR_PUNCT})", "", s)
    return s.strip()


def _cap_first(s):
    m = re.search(r"[A-Za-zāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜĀÁǍÀĒÉĚÈĪÍǏÌŌÓǑÒŪÚǓÙǕǗǙǛ]", s)
    return s[:m.start()] + s[m.start()].upper() + s[m.start() + 1:] if m else s


def _token_pinyin(tok, dic):
    if len(tok) >= 2:
        cands = dic.candidates(tok)
        if cands and len({c[0] for c in cands}) == 1:
            ced = dic.cedict.get(tok, [])
            is_proper = bool(ced) and all(e[2] for e in ced) and not any("surname" in g for e in ced for g in e[1])
            return _cap_first(cands[0][0]) if is_proper else cands[0][0]
    return "".join(("'" + s if i and s[:1] in "aeoāáǎàēéěèōóǒò" else s)
                   for i, s in enumerate(x[0] for x in py(tok, style=Style.TONE)))


def prefetch_pinyin(hanzi, dic):
    """Generate baseline word-spaced pinyin via jieba + CC-CEDICT/pypinyin."""
    import jieba
    out = []
    for tok in jieba.cut(hanzi):
        if not tok.strip():
            continue
        if CJK_RE.search(tok):
            out.append((" " if out and out[-1][-1] not in _OPEN_PUNCT else "") + _token_pinyin(tok, dic))
        else:
            for ch in tok:
                if ch in _CLOSE_PUNCT:
                    out.append(ch)
                elif ch in _OPEN_PUNCT:
                    out.append((" " if out and out[-1][-1] not in _OPEN_PUNCT else "") + ch)
                elif ch.strip():
                    out.append((" " if out and out[-1][-1] not in _OPEN_PUNCT and not out[-1][-1].isalnum() else "") + ch)
    return _cap_first(fullwidth("".join(out).strip()))


def _letters(s):
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z]", "", s.replace("v", "u"))


def hanzi_as_pinyin(hanzi):
    parts = [lazy_pinyin(t, style=Style.NORMAL) if CJK_RE.match(t) else [t]
             for t in re.findall(r"[一-鿿]+|[A-Za-z]+", hanzi)]
    return _letters("".join(x for p in parts for x in p))


def pinyin_agreement(hanzi, pinyin_ocr):
    """0..1 similarity between hanzi (as pinyin) and an OCR/caption pinyin line."""
    a, b = hanzi_as_pinyin(hanzi), _letters(pinyin_ocr)
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else None


def pinyin_fits(hanzi, pinyin):
    """True if `pinyin` (tones/spacing ignored) reads `hanzi` syllable by syllable
    (儿 also as erhua 'r', Latin words as written, digit runs spelled out)."""
    target = _letters(pinyin)
    reachable = {0}
    for tok in re.findall(r"[一-鿿]|\d+|[A-Za-z]+", hanzi):
        nxt = set()
        if tok.isdigit():
            for p in reachable:
                nxt.update(range(p + 1, len(target) + 1))
        else:
            if CJK_RE.match(tok):
                opts = {_letters(r) for r in py(tok, style=Style.NORMAL, heteronym=True)[0]}
                if tok == "儿":
                    opts.add("r")
            else:
                opts = {_letters(tok)}
            for p in reachable:
                for o in opts:
                    if o and target.startswith(o, p):
                        nxt.add(p + len(o))
        reachable = nxt
        if not reachable:
            return False
    return len(target) in reachable


def _syllable_set():
    global _SYLLABLES
    if _SYLLABLES is None:
        from pypinyin.constants import PINYIN_DICT
        s = {plain_tone(r)[0] for rs in PINYIN_DICT.values() for r in rs.split(",") if plain_tone(r)[0]}
        _SYLLABLES = s | {"r", "n", "ng", "m", "hm", "hng"}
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


def syllables(pinyin, skip_words=()):
    """Split `pinyin` into [(start, end, plain, tone)]. Non-pinyin tokens and
    English words listed in `skip_words` are skipped."""
    sylls = _syllable_set()
    skip = {w.lower() for w in skip_words}
    out = []
    for m in re.finditer(r"[A-Za-zÀ-ɏǜ-ͯ]+", unicodedata.normalize("NFC", pinyin)):
        tok, base = m.group(), m.start()
        if tok.lower() in skip:
            continue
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
    """-> [(char, syllable or None)] for each CJK char of `hanzi`, or None."""
    chars = CJK_RE.findall(hanzi)
    latin = re.findall(r"[A-Za-z]+", hanzi)
    sylls = syllables(pinyin, skip_words=latin)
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


def reading_mismatches(card_pinyin, words, hanzi=None):
    """Characters whose syllable in `card_pinyin` differs from the reading of
    the chosen dictionary entry: [(char, card, entry)]."""
    text = hanzi if hanzi is not None else "".join(w["word"] for w in words)
    al = align(text, card_pinyin)
    if al is None:
        return []
    out, i = [], 0
    for w in words:
        n = len(CJK_RE.findall(w["word"]))
        own = syllables(w["pinyin"])
        mine = al[i:i + n]
        i += n
        if (not w.get("entry") or w["entry"] == "NAME"
                or len(own) != sum(1 for _, s in mine if s)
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
