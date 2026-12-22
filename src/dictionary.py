"""HSK 3.0 lists, CC-CEDICT entries, show names, jieba segmentation, cue filtering,
and HSK levelling.

Entry choices use the model's own string tokens ('A'..'F', 'NAME', or '') and
1-based gloss numbers ([1, 2]) throughout—no sentinel integer conversions.
"""
import functools
import json
import re
from pathlib import Path

import jieba

from paths import CJK_RE, DECKS, RESOURCES, deck_of, load_json
from pinyin import BREVE_TO_CARON, INTERJECTIONS, numeric_to_marks, pinyin_agreement, word_pinyin

LEVELS = ["1", "2", "3", "4", "5", "6", "7-9"]
LEVEL_NUM = {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7-9": 7}
HSK_BANDS = ("HSK2", "HSK3", "HSK4", "HSK5", "HSK6", "HSK7-9")
UNKNOWN = 99
NON_HSK_LEVELS_PATH = RESOURCES / "non_hsk_levels.json"

MAX_GLOSSES = 60
MAX_GLOSS_LEN = 60
MAX_ENTRIES = 6
MAX_PICKED_GLOSSES = 3
LETTERS = "ABCDEF"

MIN_CONF = 0.6
MIN_CUE_SECONDS = 0.2
MIN_AGREEMENT = 0.6


@functools.lru_cache(maxsize=1)
def load_hsk():
    info = {}
    for lv in LEVELS:
        for e in json.loads((RESOURCES / "hsk" / f"{lv}.json").read_text(encoding="utf-8")):
            w = e["simplified"]
            if w not in info:
                f = e["forms"][0]
                info[w] = {"level": LEVEL_NUM[lv], "pinyin": f["transcriptions"]["pinyin"],
                           "gloss": "; ".join(f["meanings"][:2])}
    for w, e in list(info.items()):
        if len(w) > 1 and w.endswith("儿") and w[:-1] not in info:
            info[w[:-1]] = e
    return info


_CEDICT_XREF = re.compile(r"[^\s\[|(,;:]+?\|([^\s\[|]+)\[[^\]]+\]")
_CEDICT_PY = re.compile(r"\s*\[[A-Za-z0-9:, ]+\]")
_VARIANT_REF = re.compile(r"^(?:erhua variant of|see) (?:[^|\[\s]+\|)?([^\[\s]+)")


def _clean_gloss(g):
    g = _CEDICT_XREF.sub(r"\1", g)
    g = _CEDICT_PY.sub("", g)
    return re.sub(r"\s{2,}", " ", g).strip()


@functools.lru_cache(maxsize=1)
def load_cedict():
    entries = {}
    for line in (RESOURCES / "dict" / "cedict.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^\S+ (\S+) \[([^\]]*)\] /(.*)/$", line)
        if not m:
            continue
        simp, pron, gloss = m.groups()
        # Keep exact gloss positions (including CL:) so saved 1-based picks never shift.
        glosses = [g for g in gloss.split("/") if g and not g.startswith("variant of")]
        if glosses:
            entries.setdefault(simp, []).append((pron, glosses, pron[:1].isupper()))

    def follow(word, depth=2):
        cands = entries.get(word)
        if not cands:
            return []
        base = next((x for x in cands if not x[2]), cands[0])
        out = []
        for g in base[1]:
            if g.startswith("CL:"):
                continue
            vm = _VARIANT_REF.match(g) if depth else None
            if vm and vm.group(1) in entries and vm.group(1) != word:
                out.extend(follow(vm.group(1), depth - 1))
            else:
                out.append(_clean_gloss(g))
        return [x for x in dict.fromkeys(out) if x]

    # Clean each gloss 1-to-1 in place (preserving every gloss's index):
    # strip raw [pinyin]/trad|simp markup and resolve "erhua variant of"/"see" refs.
    resolved = {}
    for simp, cands in entries.items():
        out = []
        for pron, glosses, proper in cands:
            cleaned = []
            for g in glosses:
                vm = _VARIANT_REF.match(g)
                if vm and vm.group(1) in entries and vm.group(1) != simp:
                    repl = "; ".join(follow(vm.group(1))[:2])
                    cleaned.append(repl or _clean_gloss(g))
                else:
                    cleaned.append(_clean_gloss(g))
            out.append((pron, cleaned, proper))
        resolved[simp] = out
    return resolved


def load_names(path):
    names = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        name, _, gloss = line.partition("\t")
        if name.strip():
            names[name.strip()] = gloss.strip()
    return names


def load_non_hsk_levels(path=NON_HSK_LEVELS_PATH):
    """Load Gemini-Decision-graded difficulty levels for non-HSK words -> {word: int}."""
    data = load_json(path, {})
    words = data.get("words", data) if isinstance(data, dict) else {}
    return {w: (v["level"] if isinstance(v, dict) else v) for w, v in words.items()
            if (isinstance(v, dict) and isinstance(v.get("level"), int)) or isinstance(v, int)}


def sentence_level(words):
    """-> (level, has_name, learnable)."""
    levels = [w["level"] for w in words if not w["is_name"] or w["level"] > 0]
    has_unknown = any(lv == UNKNOWN for lv in levels)
    max_lv = max((lv for lv in levels if lv != UNKNOWN), default=0)
    return (UNKNOWN if has_unknown else max_lv,
            any(w["is_name"] and w["level"] == 0 for w in words),
            has_unknown or max_lv > 0)


def exact_hsk_level(word):
    """Official HSK 3.0 level of `word` (1..7), or UNKNOWN if not directly in HSK 3.0."""
    h = load_hsk().get(word)
    return h["level"] if h else UNKNOWN


def level_name(lv):
    return ("HSK2" if lv <= 2 else "HSK3" if lv == 3 else "HSK4" if lv == 4
            else "HSK5" if lv == 5 else "HSK6" if lv == 6 else "HSK7-9")


def cue_skip_reason(cue):
    """Fast deterministic quality filter on a raw cue (no jieba needed)."""
    hanzi = cue["hanzi"]
    if not CJK_RE.search(hanzi):
        return "no hanzi"
    if cue.get("conf", 1.0) < MIN_CONF:
        return "low OCR confidence"
    if cue["end"] - cue["start"] < MIN_CUE_SECONDS:
        return "cue too short for a clip"
    agreement = pinyin_agreement(hanzi, cue.get("pinyin_ocr", "").translate(BREVE_TO_CARON))
    if agreement is not None and agreement < MIN_AGREEMENT:
        return "hanzi/pinyin mismatch"
    return None


class Dictionary:
    """HSK lists + CC-CEDICT + show character names + jieba segmentation."""

    def __init__(self, names=None):
        self.hsk = load_hsk()
        self.cedict = load_cedict()
        self.non_hsk = load_non_hsk_levels()
        self.names = names or {}
        for w in self.hsk:
            jieba.add_word(w)
        for w in self.names:
            jieba.add_word(w, freq=100000)
        jieba.initialize()

    def _cedict_entries(self, word):
        cands = self.cedict.get(word, [])
        common = [e for e in cands if not e[2]]
        return (common or cands)[:MAX_ENTRIES]

    def decompose_level(self, word):
        n = len(word)
        best = [None] * (n + 1)
        best[0] = 0
        for i in range(1, n + 1):
            for j in range(max(0, i - 4), i):
                if best[j] is None:
                    continue
                part = word[j:i]
                lv = self.hsk.get(part, {}).get("level")
                if lv is None and (all(c in INTERJECTIONS for c in part) or (part == "儿" and j > 0)):
                    lv = 0
                if lv is not None:
                    cand = max(best[j], lv)
                    if best[i] is None or cand < best[i]:
                        best[i] = cand
        return best[n]

    def exact_hsk_level(self, word):
        """Official HSK 3.0 level of `word` (1..7), or UNKNOWN if not directly in HSK 3.0."""
        return exact_hsk_level(word)

    def is_dict_word(self, word):
        """True when `word` is an actual CC-CEDICT or HSK 3.0 headword."""
        return word in self.cedict or word in self.hsk

    def split_compound(self, word, *, keep_unmatched=False, include_names=False):
        """Greedy longest-match decomposition of `word` into dictionary subwords
        (excluding the whole word itself). When `keep_unmatched=True`, unmatched
        single characters are preserved in order so the result spells `word`."""
        has_entry = self.candidates if include_names else self.is_dict_word
        out, i, n = [], 0, len(word)
        while i < n:
            hit = next((word[i:j] for j in range(n, i, -1) if (i, j) != (0, n) and has_entry(word[i:j])), None)
            if hit:
                out.append(hit)
                i += len(hit)
            else:
                if keep_unmatched:
                    out.append(word[i])
                i += 1
        return out

    def word_info(self, word):
        def row(py, lv, gloss, is_name=False):
            return {"word": word, "pinyin": py, "level": lv, "gloss": gloss, "is_name": is_name}
        if all(c in INTERJECTIONS for c in word):
            return row(word_pinyin(word), 0, "(interjection)")
        if word in self.names:
            return row(word_pinyin(word), 0, self.names[word], True)
        cands = self.cedict.get(word, [])
        if h := self.hsk.get(word):
            return row(h["pinyin"], h["level"], h["gloss"], bool(cands) and all(e[2] for e in cands))
        ced = next((x for x in cands if not x[2]), cands[0]) if cands else None
        ced_gloss = "; ".join(ced[1][:2]) if ced else ""
        if ced and ced[2]:
            return row(word_pinyin(word), 0, ced_gloss, True)
        if word in self.non_hsk:
            return row(word_pinyin(word), self.non_hsk[word], ced_gloss)
        if (lv := self.decompose_level(word)) is not None:
            gloss = ced_gloss or "; ".join(filter(None, (self.hsk.get(c, {}).get("gloss") for c in word)))
            return row(word_pinyin(word), lv, gloss)
        return row(word_pinyin(word), UNKNOWN, ced_gloss)

    def candidates(self, word):
        """-> [(pinyin_marks, [gloss])]; [] if in no dictionary."""
        if word in self.names:
            return [(word_pinyin(word), [self.names[word] or "(name)"])]
        cands = self._cedict_entries(word)
        if cands:
            return [(numeric_to_marks(p), g[:MAX_GLOSSES]) for p, g, _ in cands]
        h = self.hsk.get(word)
        if h:
            return [(h["pinyin"].replace(" ", ""), [g.strip() for g in h["gloss"].split(";")])]
        return []

    def glued(self, word):
        """Multi-char word in no dictionary (not an interjection): returns its
        dictionary subwords so the model can split it."""
        if len(word) < 2 or self.candidates(word) or all(c in INTERJECTIONS for c in word):
            return []
        return [word[i:j] for i in range(len(word)) for j in range(i + 1, len(word) + 1)
                if (i, j) != (0, len(word)) and self.candidates(word[i:j])]

    def describe(self, word):
        cands = self.candidates(word)
        if not cands:
            if all(c in INTERJECTIONS for c in word):
                return f'{word}: (interjection; entry "")'
            if self.glued(word):
                return (f'{word}: (not in the dictionary: split it into dictionary words, '
                        'or entry "NAME" if it\'s a name)')
            return f'{word}: (not in the dictionary; entry "")'
        parts = []
        for i, (pron, glosses) in enumerate(cands):
            shown = [(j, g) for j, g in enumerate(glosses, 1) if not g.startswith("CL:")]
            if not shown:
                shown = list(enumerate(glosses, 1))
            gl = " | ".join(f"{j} {g[:MAX_GLOSS_LEN]}" for j, g in shown)
            parts.append(f"{LETTERS[i]}) {pron}: {gl}")
        return f"{word}: " + "  ".join(parts)

    def word(self, w, entry="A", glosses=(1, 2)):
        """Build a breakdown row for word `w` with model entry ('A'..'F'|'NAME'|'')
        and 1-based gloss numbers."""
        out = dict(self.word_info(w))
        e = (entry or "").strip().upper()
        if w in self.names:
            return dict(out, entry="", glosses=[])
        if e == "NAME":
            return dict(out, entry="NAME", glosses=[], gloss="(name)", is_name=True, level=0)
        cands = self.candidates(w)
        if not cands:
            return dict(out, entry="", glosses=[], gloss="" if self.glued(w) else out.get("gloss", ""))
        if not e:
            return dict(out, entry="", glosses=[], gloss="")
        idx = LETTERS.index(e) if len(e) == 1 and e in LETTERS else -1
        if not (0 <= idx < len(cands)):
            idx, e = 0, "A"
        pron, gl = cands[idx]
        picked = [k for k in dict.fromkeys(glosses) if 1 <= k <= len(gl)][:MAX_PICKED_GLOSSES]
        if not picked:
            picked = list(range(1, min(2, len(gl)) + 1))
        out.update(pinyin=pron, gloss="; ".join(gl[k - 1] for k in picked), entry=e, glosses=picked)
        return out

    def segment(self, text):
        return [t for t in jieba.cut(text) if CJK_RE.search(t)]

    def default_words(self, text):
        return [self.word(t) for t in self.segment(text)]

    def filter_cue(self, cue):
        """Enrich a raw cue with skip/words/level (used by source loading and tests)."""
        out = dict(cue)
        skip = cue_skip_reason(cue)
        if skip:
            return dict(out, skip=skip, level=None, has_name=False, words=[])
        words = [self.word_info(t) for t in self.segment(cue["hanzi"])]
        lv, has_name, learnable = sentence_level(words)
        return dict(out, skip=None if learnable else "nothing to learn",
                    level=lv, has_name=has_name, words=words)


_DICTS = {}


def dict_for(deck_or_vdir):
    d = deck_or_vdir if deck_or_vdir in DECKS else deck_of(deck_or_vdir)
    if d not in _DICTS:
        names = DECKS[d]["names"]
        _DICTS[d] = Dictionary(load_names(names) if names else None)
    return _DICTS[d]


def source_cues(vdir, dic=None):
    """Kept source cues directly from cues.json (no intermediate classified.json)."""
    dic = dic or dict_for(vdir)
    cues = load_json(Path(vdir) / "cues.json", [])
    return [c for c in map(dic.filter_cue, cues) if not c["skip"]]
