"""OCR engine and format-independent handling of its output boxes."""
from paths import CJK_RE


def make_ocr(threads=8):
    """-> run(img) returning [(box, text, score), ...] via RapidOCR (PP-OCRv6).
    The orientation classifier is off: subtitles are never upside down, and it
    sometimes flipped correct boxes. The engine's default (all cores) is slower
    than a capped thread count because the threads contend."""
    from rapidocr import RapidOCR
    eng = RapidOCR(params={
        "Global.use_cls": False,
        "Global.log_level": "warning",
        "EngineConfig.onnxruntime.intra_op_num_threads": threads,
    })

    def run(img):
        r = eng(img)
        if r is None or r.boxes is None or r.txts is None:
            return []
        return list(zip([b.tolist() for b in r.boxes], r.txts,
                        [float(s) for s in r.scores]))
    return run


def crop_and_upscale(ink, pad=24, *, require_cols=False):
    """Horizontally crop grayscale `ink` to its text extent, convert to BGR, and 2x upscale."""
    import cv2
    import numpy as np
    cols = np.where((ink >= 128).sum(axis=0) >= 2)[0]
    if len(cols):
        ink = ink[:, max(0, cols[0] - pad):cols[-1] + pad + 1]
    elif require_cols:
        return None
    return cv2.resize(cv2.merge([ink, ink, ink]), None, fx=2.0, fy=2.0,
                      interpolation=cv2.INTER_CUBIC)


def merge_seams(row):
    """Remove text read twice where two neighbouring boxes on a line overlap
    (e.g. '哦，' + '，那再猜一下'). The repeat is dropped only if the boxes'
    overlap is wide enough to hold the repeated characters, so genuine repeats
    split across boxes that merely touch (谢 + 谢, '..' + '.') are kept."""
    out = []
    for b in row:
        if out:
            p = out[-1]
            overlap = p["x1"] - b["x"]
            if overlap > 0:
                char_w = max((p["x1"] - p["x"]) / max(len(p["text"]), 1),
                             (b["x1"] - b["x"]) / max(len(b["text"]), 1))
                for k in range(min(len(p["text"]), len(b["text"]) - 1), 0, -1):
                    if p["text"].endswith(b["text"][:k]) and overlap >= 0.5 * k * char_w:
                        b = {**b, "text": b["text"][k:]}
                        break
        out.append(b)
    return out


def text_rows(res):
    """OCR boxes -> text lines, top to bottom: [(y_center, text, score, is_cjk)].
    Boxes are grouped into lines by vertical position; within a line, a box
    that re-reads a region already covered (>50% overlap, e.g. 'Classes s')
    is dropped, and text read twice at a seam is merged."""
    boxes = []
    for box, text, score in res:
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        boxes.append({"yc": (min(ys) + max(ys)) / 2, "h": max(ys) - min(ys),
                      "x": min(xs), "x1": max(xs), "text": text.strip(),
                      "score": float(score)})
    boxes.sort(key=lambda b: b["yc"])
    rows = []
    for b in boxes:
        if rows and abs(b["yc"] - rows[-1][-1]["yc"]) < max(b["h"], rows[-1][-1]["h"]) * 0.6:
            rows[-1].append(b)
        else:
            rows.append([b])
    out = []
    for row in rows:
        row.sort(key=lambda b: b["x"])
        kept = []
        for b in row:
            if kept:
                p = kept[-1]
                overlap = min(p["x1"], b["x1"]) - max(p["x"], b["x"])
                minw = min(p["x1"] - p["x"], b["x1"] - b["x"])
                if minw > 0 and overlap > 0.5 * minw:
                    if len(b["text"]) > len(p["text"]):
                        kept[-1] = b
                    continue
            kept.append(b)
        row = merge_seams(kept)
        text = " ".join(b["text"] for b in row)
        n_cjk = len(CJK_RE.findall(text))
        out.append((sum(b["yc"] for b in row) / len(row), text,
                    sum(b["score"] for b in row) / len(row),
                    n_cjk >= max(1, len(text) * 0.2)))
    return out
