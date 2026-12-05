"""HSK 3.0 word lists, CC-CEDICT entries, character names, jieba segmentation,
and sentence HSK levelling.

Replaces the split between classify.Classifier and cards.Dictionary with one
cached Dictionary per deck (paths.DECKS).
"""
import json
import re

import jieba

from paths import CJK_RE, DECKS, RESOURCES, deck_of
from pinyin import INTERJECTIONS, numeric_to_marks, word_pinyin

LEVELS = ["1", "2", "3", "4", "5", "6", "7-9"]
LEVEL_NUM = {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7-9": 7}
UNKNOWN = 99

MAX_GLOSSES = 60     # show all glosses per entry in prompts
MAX_GLOSS_LEN = 60
MAX_ENTRIES = 6
MAX_PICKED_GLOSSES = 3
# Entries are lettered and glosses numbered from 1 in prompts so models don't
# confuse the two indices.
LETTERS = "ABCDEF"
BLANK_ENTRY = -1     # entry "": no dictionary entry fits (or unlisted word)
NAME_ENTRY = -2      # entry "NAME": a proper noun / brand name
INVALID_ENTRY = -3   # unrecognized entry token


def load_hsk():
    info = {}  # word -> {"level": int, "pinyin": str, "gloss": str}
    for lv in LEVELS:
        for e in json.loads((RESOURCES / "hsk" / f"{lv}.json").read_text(encoding="utf-8")):
            w = e["simplified"]
            if w in info:
                continue
            form = e["forms"][0]
            info[w] = {
                "level": LEVEL_NUM[lv],
                "pinyin": form["transcriptions"]["pinyin"],
                "gloss": "; ".join(form["meanings"][:2]),
            }
    # Erhua variants: HSK lists 玩儿/哪儿/...; speech subtitles often drop the 儿.
    for w, e in list(info.items()):
        if len(w) > 1 and w.endswith("儿") and w[:-1] not in info:
            info[w[:-1]] = e
    return info


def load_cedict():
    """-> {simplified: [(pinyin_numeric, [gloss], is_proper)]} in file order
    ('variant of' glosses dropped; entries left empty dropped)."""
    entries = {}
    for line in (RESOURCES / "dict" / "cedict.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^\S+ (\S+) \[([^\]]*)\] /(.*)/$", line)
        if not m:
            continue
        simp, pron, gloss = m.groups()
        glosses = [g for g in gloss.split("/") if g and not g.startswith("variant of")]
        if glosses:
            entries.setdefault(simp, []).append((pron, glosses, pron[:1].isupper()))
    return entries


def load_names(path):
    """-> {name: gloss} from a 'name<TAB>gloss' file (a show's characters)."""
    names = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, _, gloss = line.partition("\t")
        if name.strip():
            names[name.strip()] = gloss.strip()
    return names


def sentence_level(words):
    """-> (level, has_name, learnable) from a card's word breakdown rows.
    Names count for the level only when they are HSK words (北京); has_name
    (left out of Listening on MC) is true only for names outside HSK lists."""
    levels = [w["level"] for w in words if not w["is_name"] or w["level"] > 0]
    has_unknown = any(lv == UNKNOWN for lv in levels)
    max_lv = max((lv for lv in levels if lv != UNKNOWN), default=0)
    return (UNKNOWN if has_unknown else max_lv,
            any(w["is_name"] and w["level"] == 0 for w in words),
            has_unknown or max_lv > 0)


def level_name(lv, merge_34=False):
    band = "HSK2" if lv <= 2 else "HSK3" if lv == 3 else "HSK4" if lv == 4 else "HSK5+"
    return "HSK3-4" if merge_34 and band in ("HSK3", "HSK4") else band


class Dictionary:
    """HSK lists + CC-CEDICT + show character names + jieba segmentation."""

    def __init__(self, names=None):
        self.hsk = load_hsk()
        self.cedict = load_cedict()
        self.names = names or {}
        for w in self.hsk:
            jieba.add_word(w)
        for w in self.names:
            jieba.add_word(w, freq=100000)  # keep show character names whole
        jieba.initialize()

    def _cedict_entries(self, word):
        """Offered CC-CEDICT entries: proper-noun entries (surnames, places) are
        omitted when the word also has common-word entries."""
        cands = self.cedict.get(word, [])
        common = [e for e in cands if not e[2]]
        return (common or cands)[:MAX_ENTRIES]

    def _cedict_default(self, word):
        cands = self.cedict.get(word)
        if not cands:
            return None
        e = next((x for x in cands if not x[2]), cands[0])
        return e[0], "; ".join(e[1][:2]), e[2]

    def decompose_level(self, word):
        """Min over full covers of `word` by HSK subwords of max HSK level; None if impossible."""
        n = len(word)
        best = [None] * (n + 1)
        best[0] = 0
        for i in range(1, n + 1):
            for j in range(max(0, i - 4), i):
                if best[j] is None:
                    continue
                part = word[j:i]
                lv = self.hsk.get(part, {}).get("level")
                if lv is None and (all(c in INTERJECTIONS for c in part)
                                   or (part == "儿" and j > 0)):  # 点儿, 天呐
                    lv = 0
                if lv is None:
                    continue
                cand = max(best[j], lv)
                if best[i] is None or cand < best[i]:
                    best[i] = cand
        return best[n]

    def word_info(self, word):
        """-> dict(word, pinyin, level, gloss, is_name). level=UNKNOWN if unplaceable."""
        if all(c in INTERJECTIONS for c in word):
            return {"word": word, "pinyin": word_pinyin(word), "level": 0,
                    "gloss": "(interjection)", "is_name": False}
        if word in self.names:
            return {"word": word, "pinyin": word_pinyin(word), "level": 0,
                    "gloss": self.names[word], "is_name": True}
        h = self.hsk.get(word)
        if h:
            # 北京, 中国: HSK words (levelled normally), still marked as names
            # when CC-CEDICT only lists them as proper nouns.
            cands = self.cedict.get(word, [])
            proper = bool(cands) and all(e[2] for e in cands)
            return {"word": word, "pinyin": h["pinyin"], "level": h["level"],
                    "gloss": h["gloss"], "is_name": proper}
        ced = self._cedict_default(word)
        if ced and ced[2]:
            return {"word": word, "pinyin": word_pinyin(word), "level": 0,
                    "gloss": ced[1], "is_name": True}
        lv = self.decompose_level(word)
        if lv is not None:
            gloss = ced[1] if ced else "; ".join(
                filter(None, (self.hsk.get(c, {}).get("gloss") for c in word)))
            return {"word": word, "pinyin": word_pinyin(word), "level": lv,
                    "gloss": gloss, "is_name": False}
        if ced:
            return {"word": word, "pinyin": word_pinyin(word), "level": UNKNOWN,
                    "gloss": ced[1], "is_name": False}
        return {"word": word, "pinyin": word_pinyin(word), "level": UNKNOWN,
                "gloss": "", "is_name": False}

    def candidates(self, word):
        """-> [(pinyin_marks, [gloss])]; [] if the word is in no dictionary."""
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
        """Multi-character word in no dictionary (not an interjection): jieba
        glued a phrase (几张, 太棒了). -> dictionary subwords inside it, else []."""
        if len(word) < 2 or self.candidates(word) or all(c in INTERJECTIONS for c in word):
            return []
        return [word[i:j] for i in range(len(word)) for j in range(i + 1, len(word) + 1)
                if (i, j) != (0, len(word)) and self.candidates(word[i:j])]

    def parse_choice(self, entry, glosses):
        """Model's ('B', [1, 3]) -> (1, [0, 2]); '' -> BLANK_ENTRY; 'NAME' -> NAME_ENTRY."""
        raw = entry.strip().upper()
        if not raw:
            return BLANK_ENTRY, []
        if raw == "NAME":
            return NAME_ENTRY, []
        if len(raw) == 1 and raw in LETTERS:
            return LETTERS.index(raw), [g - 1 for g in glosses]
        return INVALID_ENTRY, [g - 1 for g in glosses]

    def default(self, word):
        return 0, [0, 1]

    def describe(self, word):
        """Prompt line for a word: its lettered entries and numbered glosses."""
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
            gl = " | ".join(f"{j} {g[:MAX_GLOSS_LEN]}" for j, g in enumerate(glosses, 1))
            parts.append(f"{LETTERS[i]}) {pron}: {gl}")
        return f"{word}: " + "  ".join(parts)

    def word(self, w, entry, glosses):
        """-> breakdown row {word, pinyin, level, gloss, is_name, entry, glosses}
        for a chosen entry. NAME_ENTRY marks proper nouns/brands (even when the
        word also exists in CC-CEDICT, e.g. 油管). BLANK_ENTRY keeps a blank
        gloss when no sense fits. Out-of-range indices fall back to default."""
        out = dict(self.word_info(w))
        if w in self.names:
            return dict(out, entry=BLANK_ENTRY, glosses=[])
        if entry == NAME_ENTRY:
            return dict(out, entry=NAME_ENTRY, glosses=[], gloss="(name)", is_name=True, level=0)
        cands = self.candidates(w)
        if not cands:
            return dict(out, entry=BLANK_ENTRY, glosses=[],
                        gloss="" if self.glued(w) else out.get("gloss", ""))
        if entry == BLANK_ENTRY:
            return dict(out, entry=BLANK_ENTRY, glosses=[], gloss="")
        if not (0 <= entry < len(cands)):
            entry, _ = self.default(w)
        pron, gl = cands[entry]
        picked = ([g for g in dict.fromkeys(glosses) if 0 <= g < len(gl)][:MAX_PICKED_GLOSSES]
                  or [0, 1][:len(gl)])
        out.update(pinyin=pron, gloss="; ".join(gl[g] for g in picked), entry=entry, glosses=picked)
        return out

    def segment(self, text):
        return [t for t in jieba.cut(text) if CJK_RE.search(t)]

    def default_words(self, text):
        return [self.word(t, *self.default(t)) for t in self.segment(text)]


_DICTS = {}


def dict_for(deck_or_vdir):
    """Cached Dictionary for a deck name ('mc'|'peppa') or video directory."""
    d = deck_or_vdir if deck_or_vdir in DECKS else deck_of(deck_or_vdir)
    if d not in _DICTS:
        names = DECKS[d]["names"]
        _DICTS[d] = Dictionary(load_names(names) if names else None)
    return _DICTS[d]
