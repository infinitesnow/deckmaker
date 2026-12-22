"""Chinese-only hardsub OCR format (bright outlined hanzi in a vertical crop band).

Used by vocab_deck.py as a fallback when a drama/video has no downloadable Chinese
VTT captions. Not registered in formats.FORMATS auto-detection so Mandarin Corner
layout detection stays unaffected.
"""
import numpy as np

from formats.base import Format, outlined_text_map
from ocr import crop_and_upscale, text_rows
from paths import CJK_RE
from pinyin import normalize_text

NEAR_DARK = np.ones((11, 11), np.uint8)


class HardsubCjkFormat(Format):
    name = "hardsub_cjk"
    min_text_px = 80
    merge_gap = 0.4

    def __init__(self, crop_y=(0.60, 0.96), min_conf=0.65):
        self.crop_y, self.min_conf = crop_y, min_conf

    def region(self, frame):
        h = frame.shape[0]
        return frame[int(h * self.crop_y[0]):int(h * self.crop_y[1])]

    def text_map(self, bgr):
        return outlined_text_map(bgr, 140, 160, 225, 210, NEAR_DARK)

    def read(self, ocr, ink):
        rgb = crop_and_upscale(ink, pad=16, require_cols=True)
        rows = [r for r in text_rows(ocr(rgb)) if r[3]] if rgb is not None else []
        if not rows:
            return "", "", "", 0.0
        hanzi = normalize_text("".join(r[1].replace(" ", "") for r in rows))
        return hanzi, "", "", sum(r[2] for r in rows) / len(rows)

    def accept(self, hanzi, pinyin, english, conf):
        return bool(CJK_RE.search(hanzi) and conf >= self.min_conf)

    def detect(self, frame, ocr):
        return self.accept(*self.read(ocr, self.text_map(self.region(frame))[0]))
