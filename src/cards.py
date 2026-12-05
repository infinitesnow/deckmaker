"""Final cards: source cards (classified.json) restructured by the cleanup pass.

A final card is made of pieces of source cards, [key, a, b]: the source card
with start key `key`, from its a-th to its b-th significant character (CJK,
letters, digits; punctuation and spaces don't count, so a model can't move a
cut by rewriting them). A whole card is [key, 0, n]. Joining consecutive whole
cards merges them; a piece that stops inside a card splits it.

Shared by cleanup.py (builds the specs), audio_check.py and finalize.py (turns
specs into cards.json). Also: CC-CEDICT candidates for a word, and pinyin
syllables aligned with the hanzi (to split a card's pinyin and to compare it
with the readings of the chosen dictionary entries).
"""
import re
import unicodedata

from pypinyin import Style, lazy_pinyin

from classify import INTERJECTIONS, numeric_to_marks, word_pinyin

CJK_RE = re.compile(r"[一-鿿]")
MAX_GLOSSES = 60     # glosses shown per entry: all of them in practice
MAX_GLOSS_LEN = 60
MAX_ENTRIES = 6
MIN_SPLIT_CJK = 4  # both parts of a split card need this many characters
# entries are lettered and glosses numbered from 1 in the prompt: with both
# numbered from 0 the model mixed them up (的 'bull's-eye' for gloss 3)
LETTERS = "ABCDEF"
NAME_ENTRY = -2  # entry "NAME": a name that isn't in the dictionary
SENTENCE_END = "。！？!?…"


def significant(s):
    return [c for c in s if CJK_RE.match(c) or (c.isalnum() and c.isascii())]


def cjk(s):
    return "".join(CJK_RE.findall(s))


def piece_text(hanzi, a, b):
    """The raw text of characters a..b (significant-character offsets) of
    `hanzi`, with the punctuation that follows the b-th character, and none
    before the a-th."""
    pos = [i for i, c in enumerate(hanzi) if CJK_RE.match(c) or (c.isalnum() and c.isascii())]
    if a >= len(pos):
        return ""
    start = pos[a]
    end = pos[b] if b < len(pos) else len(hanzi)
    return hanzi[start:end].strip()


# ---------------------------------------------------------------- dictionary
class Dictionary:
    """CC-CEDICT candidates per word, plus names and the HSK list (via a
    classify.Classifier) for words CC-CEDICT lacks."""

    def __init__(self, classifier):
        self.cl = classifier

    def candidates(self, word):
        """-> [(pinyin_marks, [gloss])]; [] if the word is in no dictionary."""
        if word in self.cl.names:
            return [(word_pinyin(word), [self.cl.names[word] or "(name)"])]
        cands = self._entries(word)
        if cands:
            return [(numeric_to_marks(p), g[:MAX_GLOSSES]) for p, g, _ in cands]
        h = self.cl.hsk.get(word)
        if h:
            return [(h["pinyin"].replace(" ", ""), [g.strip() for g in h["gloss"].split(";")])]
        return []

    def _entries(self, word):
        """CC-CEDICT entries offered for a word: proper-noun entries (surnames,
        places) are left out when the word also has common-word entries."""
        cands = self.cl.cedict_all.get(word, [])
        common = [e for e in cands if not e[2]]
        return (common or cands)[:MAX_ENTRIES]

    def parse_choice(self, entry, glosses):
        """Model's ("B", [1, 3]) -> (1, [0, 2]); "" -> -1."""
        if entry.strip().upper() == "NAME":
            return NAME_ENTRY, []
        e = LETTERS.find(entry.strip().upper()[:1]) if entry.strip() else -1
        return e, [g - 1 for g in glosses]

    def default(self, word):
        """The entry and glosses the first pass showed: the first common entry."""
        return 0, [0, 1]

    def describe(self, word):
        """Prompt line for a word: its numbered entries and glosses."""
        cands = self.candidates(word)
        if not cands:
            if all(c in INTERJECTIONS for c in word):
                return f"{word}: (interjection; entry \"\")"
            if self.glued(word):
                return f"{word}: (not in the dictionary: split it into dictionary words, or entry \"NAME\" if it's a name)"
            return f"{word}: (not in the dictionary; entry \"\")"
        parts = []
        for i, (pron, glosses) in enumerate(cands):
            gl = " | ".join(f"{j} {g[:MAX_GLOSS_LEN]}" for j, g in enumerate(glosses, 1))
            parts.append(f"{LETTERS[i]}) {pron}: {gl}")
        return f"{word}: " + "  ".join(parts)

    def glued(self, word):
        """A multi-character word that's in no dictionary (and isn't an
        interjection): jieba glued a phrase (几张, 太棒了). -> the dictionary
        words inside it, for the prompt; [] if it isn't such a word."""
        if len(word) < 2 or self.candidates(word) or all(c in INTERJECTIONS for c in word):
            return []
        return [word[i:j] for i in range(len(word)) for j in range(i + 1, len(word) + 1)
                if (i, j) != (0, len(word)) and self.candidates(word[i:j])]

    def word(self, w, entry, glosses):
        """-> breakdown row {word, pinyin, level, gloss, is_name, entry, glosses}
        for a chosen entry; an invalid choice falls back to the default."""
        info = self.cl.word_info(w)
        cands = self.candidates(w)
        out = dict(info)
        if w in self.cl.names:
            return dict(out, entry=-1, glosses=[])
        if not cands and entry == NAME_ENTRY:  # a name the model recognised (吴亦凡)
            return dict(out, entry=NAME_ENTRY, glosses=[], gloss="(name)", is_name=True, level=0)
        if not cands:  # no gloss made up from the characters' senses
            return dict(out, entry=-1, glosses=[], gloss="" if self.glued(w) else out.get("gloss", ""))
        if not (0 <= entry < len(cands)):
            entry, _ = self.default(w)
        pron, gl = cands[entry]
        picked = [g for g in dict.fromkeys(glosses) if 0 <= g < len(gl)][:2] or [0, 1][:len(gl)]
        out.update(pinyin=pron, gloss="; ".join(gl[g] for g in picked), entry=entry, glosses=picked)
        return out


# ---------------------------------------------------------------- pinyin
_TONED = {}
for base, marks in {"a": "āáǎà", "e": "ēéěè", "i": "īíǐì", "o": "ōóǒò", "u": "ūúǔù", "ü": "ǖǘǚǜ"}.items():
    for t, m in enumerate(marks, 1):
        _TONED[m] = (base, t)
_SYLLABLES = None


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
    character spans into `pinyin`. Letters that form no syllable (English
    words) are skipped as a whole token."""
    sylls = syllable_set()
    out = []
    for m in re.finditer(r"[A-Za-zÀ-ɏǜ-ͯ]+", unicodedata.normalize("NFC", pinyin)):
        tok, base = m.group(), m.start()
        plain = [plain_tone(c)[0] for c in tok]  # one char each (marks folded)
        n = len(tok)
        # dynamic programming: fewest syllables covering the token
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
            continue  # an English word or a typo: not pinyin
        for i, j in best[n]:
            p, t = plain_tone(tok[i:j])
            out.append((base + i, base + j, p, t))
    return out


def align(hanzi, pinyin):
    """-> [(char, syllable or None)] for each CJK char of `hanzi`, or None when
    the syllables can't be lined up (a 儿 without its own syllable is erhua)."""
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


def split_pinyin(hanzi, pinyin, k):
    """Card pinyin of `hanzi` cut after its k-th CJK char -> (head, tail), or None."""
    al = align(hanzi, pinyin)
    if al is None or not (0 < k < len(al)):
        return None
    last = next((s for _, s in reversed(al[:k]) if s), None)
    nxt = next((s for _, s in al[k:] if s), None)
    if last is None or nxt is None:
        return None
    cut = last[1]
    while cut < nxt[0] and not pinyin[cut].isalpha():  # punctuation stays with the head
        cut += 1
    return pinyin[:cut].strip(), pinyin[cut:].strip()


def reading_mismatches(card_pinyin, words):
    """Characters whose syllable in the card pinyin differs from the reading of
    the chosen dictionary entry: [(char, card, entry)]. Tones are compared
    only when both are full tones (neutral tone and 一/不 sandhi are fine)."""
    hanzi = "".join(w["word"] for w in words)
    al = align(hanzi, card_pinyin)
    if al is None:
        return []
    out, i = [], 0
    for w in words:
        n = len(CJK_RE.findall(w["word"]))
        own = [s for s in syllables(w["pinyin"])]
        mine = al[i:i + n]
        i += n
        if (w.get("entry", -1) < 0 or len(own) != sum(1 for _, s in mine if s)
                or all(c in INTERJECTIONS for c in w["word"])):  # 嗯 ń/en/ng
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


# colloquial readings written in caption pinyin (这个 zhèige, 那 nèi, 哪 něi):
# not a different word, so not a mismatch
SPOKEN_VARIANTS = [{"zhei", "zhe"}, {"nei", "na"}, {"nei", "nai"}, {"na", "nai"}]


def generated_pinyin(text):
    return " ".join(lazy_pinyin(text, style=Style.TONE)) if text else ""


# ---------------------------------------------------------------- windows
def windows(cards, target=6, hard_max=12, pause=1.0, scene=3.0):
    """Cut the source cards of a video into windows of about `target` cards,
    ending after a card that closes a sentence or before a pause, never past
    `hard_max`; a scene break (long silence) always ends a window. Windows are
    independent, so they can be sent in one batch."""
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


# ---------------------------------------------------------------- specs
def map_pieces(sources, texts):
    """Map final card texts onto source cards.
    sources: [(key, hanzi)]; texts: hanzi of the final cards in order.
    -> [[(key, a, b)] per final card], or None if the texts aren't exactly the
    sources' significant characters in order."""
    stream = []  # (source index, offset)
    for si, (_, h) in enumerate(sources):
        stream += [(si, k) for k in range(len(significant(h)))]
    src_chars = "".join("".join(significant(h)) for _, h in sources)
    if "".join("".join(significant(t)) for t in texts) != src_chars:
        return None
    out, pos = [], 0
    for t in texts:
        n = len(significant(t))
        if n == 0:
            return None
        span = stream[pos:pos + n]
        pos += n
        pieces = []
        for si, k in span:
            if pieces and pieces[-1][0] == si:
                pieces[-1][2] = k + 1
            else:
                pieces.append([si, k, k + 1])
        out.append([(sources[si][0], a, b) for si, a, b in pieces])
    return out


def short_cuts(card_pieces, sources_by_key):
    """Cuts that leave a part with fewer than MIN_SPLIT_CJK characters.
    card_pieces: [[(key, a, b)] per final card] for a whole window.
    -> set of final-card indices i whose boundary with card i+1 must go."""
    cuts = {}  # key -> sorted cut offsets inside that source card
    where = {}  # (key, offset) -> index of the card that ends there
    for i, pieces in enumerate(card_pieces):
        key, _, b = pieces[-1]
        n = len(significant(sources_by_key[key]["hanzi"]))
        if b < n:
            cuts.setdefault(key, []).append(b)
            where[(key, b)] = i
    bad = set()
    for key, offs in cuts.items():
        h = sources_by_key[key]["hanzi"]
        n = len(significant(h))
        bounds = [0, *sorted(offs), n]
        for x, y, z in zip(bounds, bounds[1:], bounds[2:]):
            if (len(cjk(piece_text(h, x, y))) < MIN_SPLIT_CJK
                    or len(cjk(piece_text(h, y, z))) < MIN_SPLIT_CJK):
                bad.add(where[(key, y)])
    return bad
