#!/usr/bin/env python3
"""Filter raw cues (cues.json) and add initial HSK levels, jieba words, and
pinyin -> videos/<source>/<id>/classified.json.

Deterministic, single-pass preparation:
- Drops unusable cues (no hanzi, low OCR confidence, too short for a clip,
  hanzi/on-screen pinyin disagreement, or only names/interjections).
- Uses the typed caption pinyin when available and consistent (Peppa), else
  pypinyin as a baseline before cleanup.py writes the final card pinyin.

usage: classify.py VIDEO_DIR...
"""
import argparse
import re
from pathlib import Path

import jieba

from dictionary import Dictionary, dict_for, load_names, sentence_level
from paths import CJK_RE, DECKS, deck_of, load_json, write_json
from pinyin import BREVE_TO_CARON, fullwidth, pinyin_agreement, word_pinyin

MIN_CONF = 0.6
# Cues shorter than this can't hold a clip (typed captions sometimes have ms stubs).
MIN_CUE_SECONDS = 0.2
# Below this, OCR hanzi and on-screen pinyin disagree (background junk or video glitch).
MIN_AGREEMENT = 0.6
# For typed captions, use the caption's pinyin line when it agrees this closely.
CAPTION_PINYIN_MIN = 0.9


class Classifier:
    """Filters and enriches raw cues with initial words, HSK level, and pinyin."""

    def __init__(self, names=None, caption_pinyin=False, dic=None):
        self.dic = dic or Dictionary(names)
        self.caption_pinyin = caption_pinyin

    def classify_cue(self, cue):
        out = dict(cue)
        hanzi = cue["hanzi"]
        pinyin_ocr = cue.get("pinyin_ocr", "").translate(BREVE_TO_CARON)
        agreement = pinyin_agreement(hanzi, pinyin_ocr)
        skip = ("no hanzi" if not CJK_RE.search(hanzi) else
                "low OCR confidence" if cue.get("conf", 1.0) < MIN_CONF else
                "cue too short for a clip" if cue["end"] - cue["start"] < MIN_CUE_SECONDS else
                "hanzi/pinyin mismatch" if agreement is not None and agreement < MIN_AGREEMENT
                else None)
        out.update(skip=skip, agreement=None if agreement is None else round(agreement, 3))
        if skip:
            out.update(level=None, has_name=False, words=[], pinyin="")
            return out

        words, parts = [], []
        for tok in jieba.cut(hanzi):
            if CJK_RE.search(tok):
                words.append(self.dic.word_info(tok))
                parts.append(word_pinyin(tok))
            elif tok.strip():
                parts.append(tok.strip())
        sent_pinyin = " ".join(parts)
        sent_pinyin = re.sub(r"\s+([，。！？、：；,.!?~～)）】」])", r"\1", sent_pinyin)
        sent_pinyin = re.sub(r"([(（【「])\s+", r"\1", sent_pinyin)
        if (self.caption_pinyin and agreement is not None
                and agreement >= CAPTION_PINYIN_MIN):
            sent_pinyin = fullwidth(pinyin_ocr.strip())

        lv, has_name, learnable = sentence_level(words)
        out.update(level=lv, has_name=has_name, words=words, pinyin=sent_pinyin)
        if not learnable:
            out["skip"] = "nothing to learn"
        return out


def classify_video(vdir, names=None, caption_pinyin=None):
    deck = DECKS[deck_of(vdir)]
    dic = Dictionary(load_names(names)) if names else dict_for(vdir)
    use_cap = deck["captions"] if caption_pinyin is None else caption_pinyin
    cl = Classifier(caption_pinyin=use_cap, dic=dic)
    cues = load_json(vdir / "cues.json", [])
    enriched = [cl.classify_cue(c) for c in cues]
    write_json(vdir / "classified.json", enriched, ensure_ascii=False, indent=1)
    counts = {}
    for c in enriched:
        k = c["skip"] or f"HSK{c['level']}"
        counts[k] = counts.get(k, 0) + 1
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dirs", type=Path, nargs="+",
                    help="videos/<source>/<id>/ dirs containing cues.json")
    ap.add_argument("--names", type=Path, help="override character names file")
    ap.add_argument("--caption-pinyin", action="store_true", default=None,
                    help="force using typed caption pinyin when it fits")
    args = ap.parse_args()
    for vdir in args.video_dirs:
        counts = classify_video(vdir, args.names, args.caption_pinyin)
        print(f"{vdir.name}: {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
