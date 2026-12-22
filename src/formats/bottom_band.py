"""Bottom subtitles: pinyin / hanzi / English lines on a dark band or box at
the bottom of the frame. Hanzi white or yellow; band black, grey or red, full
width or a narrow semi-transparent box. Most of the channel's videos."""
import numpy as np

from formats.base import Format, outlined_text_map
from ocr import crop_and_upscale, text_rows
from pinyin import pinyin_agreement

CROP_FRAC = 0.32               # bottom fraction of the frame holding the subtitles
TEXT_LO, TEXT_HI = 120, 185    # soft range mapping band -> black, text -> white
WHITE = 220                    # pure-white threshold for change detection
NEAR_DARK = np.ones((9, 9), np.uint8)


class BottomBand(Format):
    name = "bottom_band"

    def region(self, frame):
        return frame[int(frame.shape[0] * (1 - CROP_FRAC)):]

    def text_map(self, bgr):
        """Light text on a dark band/box: green/red min captures white and yellow glyphs."""
        return outlined_text_map(bgr, TEXT_LO, TEXT_LO, TEXT_HI, WHITE, NEAR_DARK)

    def read(self, ocr, ink):
        img = crop_and_upscale(ink, pad=24)
        rows = text_rows(ocr(img))
        cjk = [r for r in rows if r[3]]
        if not cjk:
            return "", "", "", 0.0
        hanzi = "".join(r[1].replace(" ", "") for r in cjk)
        conf = sum(r[2] for r in cjk) / len(cjk)
        top_y, bot_y = min(r[0] for r in cjk), max(r[0] for r in cjk)
        pinyin = " ".join(r[1] for r in rows if not r[3] and r[0] < top_y)
        english = " ".join(r[1] for r in rows if not r[3] and r[0] > bot_y)
        return hanzi, pinyin, english, conf

    def detect(self, frame, ocr):
        ink, _ = self.text_map(self.region(frame))
        hanzi, pinyin, english, conf = self.read(ocr, ink)
        if not hanzi or conf < 0.8 or not (pinyin or english):
            return False
        agree = pinyin_agreement(hanzi, pinyin)
        return agree is None or agree >= 0.8
