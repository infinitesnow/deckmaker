"""Interface every on-screen subtitle format implements.

The extractor (extract_cues.py) is format-agnostic: it samples frames, splits
the video into segments where the subtitle stays the same, takes a temporal
median per segment and hands it to the format to read. A format decides:
  region    which part of the frame holds the subtitle
  text_map  how to turn that region into OCR input ('ink') and a change mask
  read      how to turn OCR output into (hanzi, pinyin, english, conf)
  detect    whether a single frame shows a subtitle in this format
"""
import re

import cv2
import numpy as np

# Real bilingual subtitles have a pinyin or English line; background junk has
# none, or only a stray symbol or digit ('U', '1').
LATIN_WORD = re.compile(r"[A-Za-z\u00C0-\u024F]{2}")


def outlined_text_map(bgr, dark_thr, ink_lo, ink_hi, mask_thr, kernel):
    """Shared light-text-on-dark-outline ink + change-mask extractor."""
    t = np.minimum(bgr[:, :, 1], bgr[:, :, 2])
    near_dark = cv2.dilate((t < dark_thr).astype(np.uint8), kernel) > 0
    ink = np.clip((t.astype(np.float32) - ink_lo) / float(ink_hi - ink_lo), 0, 1) * 255
    ink[~near_dark] = 0
    return ink.astype(np.uint8), (t >= mask_thr) & near_dark


class Format:
    name = "base"
    min_text_px = 120
    merge_gap = 0.6

    def region(self, frame: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def text_map(self, region: np.ndarray):
        """-> (ink uint8 image for OCR, bool mask for change detection)"""
        raise NotImplementedError

    def read(self, ocr, ink: np.ndarray):
        """-> (hanzi, pinyin, english, conf); hanzi '' if no subtitle"""
        raise NotImplementedError

    def accept(self, hanzi: str, pinyin: str, english: str, conf: float) -> bool:
        """True if an extracted cue passes format-specific validity checks."""
        return bool(hanzi and LATIN_WORD.search(pinyin + " " + english))

    def detect(self, frame: np.ndarray, ocr) -> bool:
        """True if this frame shows a readable subtitle in this format."""
        raise NotImplementedError
