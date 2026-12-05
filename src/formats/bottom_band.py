"""Bottom subtitles: pinyin / hanzi / English lines on a dark band or box at
the bottom of the frame. Hanzi white or yellow; band black, grey or red, full
width or a narrow semi-transparent box. Most of the channel's videos."""
import cv2
import numpy as np

from formats.base import Format
from ocr import text_rows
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
        """Subtitles are light text on a dark band or box, so only light pixels
        within a few pixels of dark ones count; bright background (a white
        wall, the sky) has no dark pixels nearby and drops out.
        ink: white and yellow text are high in both G and R; the band is low in
        G. The linear ramp keeps the glyphs' anti-aliased edges, which the
        recognizer needs.
        mask: pure-white pixels only (the pinyin and English lines)."""
        t = np.minimum(bgr[:, :, 1], bgr[:, :, 2])
        near_dark = cv2.dilate((t < TEXT_LO).astype(np.uint8), NEAR_DARK) > 0
        ink = np.clip((t.astype(np.float32) - TEXT_LO) / (TEXT_HI - TEXT_LO), 0, 1) * 255
        ink[~near_dark] = 0
        return ink.astype(np.uint8), (t >= WHITE) & near_dark

    def read(self, ocr, ink):
        cols = np.where((ink >= 128).sum(axis=0) >= 2)[0]
        if len(cols):  # crop to the text's horizontal extent
            ink = ink[:, max(0, cols[0] - 24):cols[-1] + 25]
        img = cv2.resize(cv2.merge([ink, ink, ink]), None, fx=2.0, fy=2.0,
                         interpolation=cv2.INTER_CUBIC)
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
