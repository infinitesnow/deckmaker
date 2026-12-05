#!/usr/bin/env python3
"""Classify OCR'd cues by HSK 3.0 level and enrich with pinyin + word breakdown.

Input:  videos/<id>/cues.json  (from extract_cues.py)
Output: videos/<id>/classified.json with per cue, besides the cue fields:
  skip      reason the cue is unusable or not worth a card, or null
  agreement hanzi vs. on-screen pinyin consistency (qa.py), null if no pinyin
  level     HSK level of the hardest non-name word (1..7, 7 = HSK 7-9,
            99 = a word in no HSK list)
  has_name  a word is a proper noun (name / transliteration)
  words     [{word, pinyin, level, gloss, is_name}]
  pinyin    generated from the hanzi
Decks are assigned from level and has_name in build_deck.py.
Verdicts in videos/<id>/review.json (review.py) are applied first: text fixes
replace the hanzi, drops are skipped.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import jieba
from pypinyin import pinyin as py, Style

from qa import letters_similarity, pinyin_agreement, pinyin_fits
from review import coverage

from paths import RESOURCES, ROOT, pass_path
CJK_RE = re.compile(r"[一-鿿]")
# conversational interjections/fillers: never gate a sentence's level
# (呃欸呐耶嘘啾汪: seen in Peppa, in no HSK list, so they pushed cards to 5+)
INTERJECTIONS = set("嗯哦哈喽呀啦哟嘛诶唉哇嘿呵嗨哎呗咯噢喔嘞哩咦嘻呦呃欸呐耶嘘啾汪")
LEVELS = ["1", "2", "3", "4", "5", "6", "7-9"]
LEVEL_NUM = {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7-9": 7}
UNKNOWN = 99
MIN_CONF = 0.6
# a cue shorter than this can't hold its line: typed captions have
# zero-length cues (a few ms) next to the real one (seen in Peppa)
MIN_CUE_SECONDS = 0.2
# below this, the hanzi and the on-screen pinyin disagree: junk read from the
# background, or a subtitle glitched in the video itself (qa.py)
MIN_AGREEMENT = 0.6
# a clip whose transcript covers this much of the sentence holds it, whatever
# the reviewer said (seen: 'mismatch' over 他 vs 她 in the transcript)
AUDIO_COVERAGE_OK = 0.9
# --caption-pinyin: a typed pinyin line agreeing this well is the card's pinyin
CAPTION_PINYIN_MIN = 0.9


def load_hsk():
    info = {}  # word -> {"level": int, "pinyin": str, "gloss": str}
    for lv in LEVELS:
        for e in json.loads((RESOURCES / "hsk" / f"{lv}.json").read_text()):
            w = e["simplified"]
            if w in info:
                continue
            form = e["forms"][0]
            info[w] = {
                "level": LEVEL_NUM[lv],
                "pinyin": form["transcriptions"]["pinyin"],
                "gloss": "; ".join(form["meanings"][:2]),
            }
    # erhua variants: HSK lists 玩儿/哪儿/...; speech subtitles often drop the 儿
    for w, e in list(info.items()):
        if len(w) > 1 and w.endswith("儿") and w[:-1] not in info:
            info[w[:-1]] = e
    return info


def load_cedict_all():
    """-> {simplified: [(pinyin_numeric, [gloss], is_proper)]}, every entry in
    file order ('variant of' glosses left out; entries left with none dropped)."""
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


def default_entry(cands):
    """Index of the entry used when nobody chose one: the first common-word
    (lowercase) entry, else the first (as the first pass did)."""
    return next((i for i, e in enumerate(cands) if not e[2]), 0)


def load_cedict(all_entries=None):
    """-> {simplified: (pinyin_numeric, gloss, is_proper)}: the default entry, first 2 glosses."""
    out = {}
    for simp, cands in (all_entries or load_cedict_all()).items():
        pron, glosses, proper = cands[default_entry(cands)]
        out[simp] = (pron, "; ".join(glosses[:2]), proper)
    return out


TONE_MARKS = {"a": "āáǎà", "e": "ēéěè", "i": "īíǐì", "o": "ōóǒò", "u": "ūúǔù", "ü": "ǖǘǚǜ"}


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
            # the mark goes on a/e, on the o of 'ou', else on the last vowel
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


def load_names(path):
    """-> {name: gloss} from a 'name<TAB>gloss' file (a show's characters)."""
    names = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, _, gloss = line.partition("\t")
        if name.strip():
            names[name.strip()] = gloss.strip()
    return names


class Classifier:
    def __init__(self, names=None, caption_pinyin=False):
        self.hsk = load_hsk()
        self.cedict_all = load_cedict_all()
        self.cedict = load_cedict(self.cedict_all)
        self.names = names or {}
        self.caption_pinyin = caption_pinyin
        for w in self.hsk:
            jieba.add_word(w)
        for w in self.names:
            jieba.add_word(w, freq=100000)  # keep names whole
        jieba.initialize()

    def decompose_level(self, word):
        """Max HSK level over a full cover of `word` by HSK words; None if impossible."""
        n = len(word)
        best = [None] * (n + 1)  # best[i] = min over covers of max-level for word[:i]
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
            # 北京, 中国: in the HSK lists, so learnt and levelled like any word,
            # but still a name (orange on the card) when CC-CEDICT only has it
            # as a proper noun
            cands = self.cedict_all.get(word, [])
            proper = bool(cands) and all(e[2] for e in cands)
            return {"word": word, "pinyin": h["pinyin"], "level": h["level"],
                    "gloss": h["gloss"], "is_name": proper}
        ced = self.cedict.get(word)
        if ced and ced[2]:  # proper noun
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

    def classify_cue(self, cue):
        out = dict(cue)
        hanzi = cue["hanzi"]
        agreement = pinyin_agreement(hanzi, cue.get("pinyin_ocr", ""))
        skip = ("dropped in review" if cue.get("review", {}).get("text") == "drop" else
                "no hanzi" if not CJK_RE.search(hanzi) else
                "low OCR confidence" if cue.get("conf", 1.0) < MIN_CONF else
                "cue too short for a clip" if cue["end"] - cue["start"] < MIN_CUE_SECONDS else
                "hanzi/pinyin mismatch" if agreement is not None and agreement < MIN_AGREEMENT
                else None)
        out.update(skip=skip, agreement=None if agreement is None else round(agreement, 3))
        if skip:
            out.update(level=None, has_name=False, words=[], pinyin="")
            return out
        words = []
        parts = []
        for tok in jieba.cut(hanzi):
            if CJK_RE.search(tok):
                words.append(self.word_info(tok))
                parts.append(word_pinyin(tok))
            elif tok.strip():
                parts.append(tok.strip())
        sent_pinyin = " ".join(parts)
        sent_pinyin = re.sub(r"\s+([，。！？、：；,.!?~～)）】」])", r"\1", sent_pinyin)
        sent_pinyin = re.sub(r"([(（【「])\s+", r"\1", sent_pinyin)
        from_caption = (self.caption_pinyin and agreement is not None
                        and agreement >= CAPTION_PINYIN_MIN)
        if from_caption:
            sent_pinyin = fullwidth(cue["pinyin_ocr"].strip())
        # names count for the level only when they are HSK words (北京);
        # has_name (left out of Listening) only for names outside the lists
        levels = [w["level"] for w in words if not w["is_name"] or w["level"] > 0]
        has_unknown = any(l == UNKNOWN for l in levels)
        has_name = any(w["is_name"] and w["level"] == 0 for w in words)
        max_lv = max((l for l in levels if l != UNKNOWN), default=0)
        out.update(level=UNKNOWN if has_unknown else max_lv, has_name=has_name,
                   words=words, pinyin=sent_pinyin)
        fixed = pinyin_fix(cue, sent_pinyin, from_caption)
        if fixed:
            out.update(pinyin_generated=sent_pinyin, pinyin=fixed)
        if not has_unknown and max_lv == 0:  # only names and interjections
            out["skip"] = "nothing to learn"
        return out


# Characters that sound alike but look nothing alike: the OCR doesn't confuse
# them, and neither the pinyin line nor the transcript can tell them apart, so
# a "fix" that only swaps within a group is a guess (seen: 她们 -> 他们, 地 -> 的).
HOMOPHONE_GROUPS = ["他她它", "的地得"]


def only_homophone_swaps(old, new):
    if len(old) != len(new):
        return False
    diffs = [(a, b) for a, b in zip(old, new) if a != b]
    return bool(diffs) and all(any(a in g and b in g for g in HOMOPHONE_GROUPS) for a, b in diffs)


def apply_review(cue, verdict, transcript=None):
    """Overlay a review.py verdict: a text fix replaces the hanzi (the OCR'd
    text is kept in hanzi_ocr); the verdict is kept in cue['review'].
    A fix that changes nothing, or agrees less with the on-screen pinyin than
    the OCR'd text, is not applied (verdict text becomes 'ok' / 'fix rejected')."""
    if not verdict:
        return cue
    cue = dict(cue, review=verdict)
    if (verdict["audio"] == "mismatch" and transcript
            and (coverage(cue["hanzi"], transcript) or 0) >= AUDIO_COVERAGE_OK):
        cue["review"] = verdict = dict(verdict, audio="match (overruled)")
    if not cue.get("english") and verdict.get("english", "").strip():
        # the captions had no English line: the reviewer's translation
        cue.update(english=verdict["english"].strip(), english_translated=True)
    if verdict["text"] != "fix":
        return cue
    fixed = verdict["fixed_hanzi"].strip()
    if not fixed or fixed == cue["hanzi"].strip():
        cue["review"] = dict(verdict, text="ok")
        return cue
    if only_homophone_swaps(cue["hanzi"], fixed):
        cue["review"] = dict(verdict, text="fix rejected")
        return cue
    before = pinyin_agreement(cue["hanzi"], cue.get("pinyin_ocr", ""))
    after = pinyin_agreement(fixed, cue.get("pinyin_ocr", ""))
    if before is not None and after < before:
        cue["review"] = dict(verdict, text="fix rejected")
        return cue
    cue.update(hanzi_ocr=cue["hanzi"], hanzi=fixed)
    return cue


def fullwidth(pinyin):
    """ASCII sentence punctuation -> full-width, like the generated pinyin ('...' kept)."""
    pinyin = pinyin.translate(str.maketrans(",?!:;", "，？！：；"))
    return re.sub(r"(?<!\.)\.(?!\.)", "。", pinyin)


def pinyin_fix(cue, generated, from_caption=False):
    """The reviewer's corrected pinyin, if it can be trusted: it must read the
    final hanzi syllable by syllable (qa.pinyin_fits), and, unless it spells
    out digits, be at least as close to the on-screen pinyin as the generated
    line is. When the card pinyin is the typed caption line itself
    (from_caption), the fix must instead be a small edit of it. Else None."""
    fixed = cue.get("review", {}).get("fixed_pinyin", "").strip()
    # keep the card's format: lowercase start, full-width punctuation (not '...')
    if fixed[:1].isupper() and generated[:1].islower():
        fixed = fixed[0].lower() + fixed[1:]
    fixed = fullwidth(fixed)
    if not fixed or fixed == generated:
        return None
    if not pinyin_fits(cue["hanzi"], fixed):
        return None
    ocr = cue.get("pinyin_ocr", "")
    if from_caption:
        return fixed if letters_similarity(fixed, ocr) >= CAPTION_PINYIN_MIN else None
    if (ocr and not re.search(r"\d", cue["hanzi"])
            and letters_similarity(fixed, ocr) < letters_similarity(generated, ocr)):
        return None
    return fixed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dirs", type=Path, nargs="+",
                    help="videos/<id>/ dirs containing cues.json")
    ap.add_argument("--names", type=Path, help="name<TAB>gloss file of character names")
    ap.add_argument("--caption-pinyin", action="store_true",
                    help="use the typed pinyin line (captions.py) as the card pinyin when it fits")
    args = ap.parse_args()
    cl = Classifier(load_names(args.names) if args.names else None, args.caption_pinyin)
    for vdir in args.video_dirs:
        cues = json.loads((vdir / "cues.json").read_text())
        review_path = pass_path(vdir, "review.json")  # written by review.py
        review = json.loads(review_path.read_text()) if review_path.exists() else {}
        asr = json.loads(pass_path(vdir, "asr.json").read_text()) if pass_path(vdir, "asr.json").exists() else {}
        enriched = [cl.classify_cue(apply_review(c, review.get(f"{c['start']:.2f}"),
                                                 asr.get(f"{c['start']:.2f}")))
                    for c in cues]
        (vdir / "classified.json").write_text(
            json.dumps(enriched, ensure_ascii=False, indent=1))
        counts = {}
        for c in enriched:
            k = c["skip"] or f"HSK{c['level']}"
            counts[k] = counts.get(k, 0) + 1
        print(f"{vdir.name}: {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
