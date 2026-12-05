#!/usr/bin/env python3
"""Extract burned-in subtitle cues from a video via OCR, for a given format.

The video is sampled at SAMPLE_FPS; the format's change mask splits it into
segments where the subtitle stays the same; each segment's frames are combined
by a per-pixel temporal median (text is static, background moves) and read once.
Output: JSON list of cues {start, end, hanzi, pinyin_ocr, english, conf}.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formats import BY_NAME, select_format, spread_order  # noqa: E402
from ocr import CJK_RE, make_ocr  # noqa: E402

SAMPLE_FPS = 5.0        # temporal resolution of change detection
JACCARD_MIN = 0.5       # below this overlap -> new segment
MIN_SEG_S = 0.4         # discard shorter segments
MIN_TEXT_PX = 120       # fewer mask pixels than this -> "blank"
MEDIAN_FRAMES = 12      # frames per segment combined by the temporal median
# real subtitles have a pinyin or English line; junk read from the background
# has none, or a stray symbol or digit ('U', '1')
LATIN_WORD = re.compile(r"[A-Za-z\u00C0-\u024F]{2}")


def jaccard(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else inter / union


def sample_frames(video_path, n=24):
    """n frames evenly spread over the middle 90% of a local video."""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    pos = np.linspace(total * 0.05, total * 0.95, n).astype(int)
    for i in spread_order(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos[i]))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    return frames


def extract(video_path, fmt, ocr):
    """-> list of cues for video_path read with format fmt."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(fps / SAMPLE_FPS))

    cues = []
    seg_inks, seg_start, prev_mask = [], None, None

    def close_segment(end_t):
        nonlocal seg_inks, seg_start
        if seg_start is not None and end_t - seg_start >= MIN_SEG_S and seg_inks:
            if len(seg_inks) >= 3:
                pick = np.linspace(0, len(seg_inks) - 1,
                                   min(len(seg_inks), MEDIAN_FRAMES)).astype(int)
                img = np.median(np.stack([seg_inks[i] for i in pick]), axis=0).astype(np.uint8)
            else:
                img = seg_inks[len(seg_inks) // 2]
            hanzi, pinyin, english, conf = fmt.read(ocr, img)
            if hanzi and LATIN_WORD.search(pinyin + " " + english):
                cues.append({"start": round(seg_start, 2), "end": round(end_t, 2),
                             "hanzi": hanzi, "pinyin_ocr": pinyin,
                             "english": english, "conf": round(conf, 3)})
        seg_inks, seg_start = [], None

    idx = 0
    while cap.grab():
        idx += 1
        if (idx - 1) % step:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        t = (idx - 1) / fps
        ink, mask = fmt.text_map(fmt.region(frame))
        if mask.sum() < MIN_TEXT_PX:
            close_segment(t)
            prev_mask = None
        elif prev_mask is None or jaccard(mask, prev_mask) < JACCARD_MIN:
            close_segment(t)
            seg_start, seg_inks, prev_mask = t, [ink], mask
        else:
            seg_inks.append(ink)
            prev_mask = mask
    close_segment(idx / fps)
    cap.release()

    # merge consecutive cues with identical hanzi (false boundary splits);
    # compare on CJK content only so punctuation-width OCR jitter still merges
    def key(c):
        return "".join(CJK_RE.findall(c["hanzi"]))

    merged = []
    for c in cues:
        if merged and key(c) and key(merged[-1]) == key(c) and c["start"] - merged[-1]["end"] <= 0.6:
            m = merged[-1]
            m["end"], m["conf"] = c["end"], max(m["conf"], c["conf"])
            if len(c["english"]) > len(m["english"]):
                m["english"], m["pinyin_ocr"] = c["english"], c["pinyin_ocr"]
        else:
            merged.append(c)
    return merged


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="extract cues from local videos")
    ap.add_argument("videos", type=Path, nargs="+", help="video files")
    ap.add_argument("--format", choices=sorted(BY_NAME), help="skip auto-detection")
    ap.add_argument("--threads", type=int, default=8, help="OCR threads")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    ocr = make_ocr(args.threads)
    for video in args.videos:
        if args.format:
            fmt, hits = BY_NAME[args.format], {}
        else:
            fmt, hits = select_format(sample_frames(video), ocr)
        if fmt is None:
            print(f"{video}: no known format (detections {hits})")
            continue
        cues = extract(video, fmt, ocr)
        out = video.with_name("cues.json")
        out.write_text(json.dumps(cues, ensure_ascii=False, indent=1))
        print(f"{video}: format {fmt.name} {hits}, {len(cues)} cues -> {out}")
