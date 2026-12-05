"""Registry of subtitle formats and selection from sample frames.

To support a new format: subclass formats.base.Format in its own module and
add an instance to FORMATS. Selection runs every format's detect() on frames
sampled across the video; the first format to recognise MIN_HITS frames wins.
A video where no format gets there is left unprocessed.
"""
from formats.bottom_band import BottomBand

FORMATS = [BottomBand()]
BY_NAME = {f.name: f for f in FORMATS}
# Measured on 16 videos: other layouts score at most 2 of 24 frames, the
# sparsest bottom_band video 8.
MIN_HITS = 5


def spread_order(n):
    """Indices 0..n-1 ordered so that any prefix is spread over the whole range
    (0, n/2, n/4, 3n/4, ...), letting selection stop early."""
    order, step = [], n
    while step >= 1:
        order += [i for i in range(0, n, step) if i not in order]
        step //= 2
    return order


def select_format(frames, ocr):
    """frames: iterable of frames (consumed lazily, in the order given).
    -> (format or None, {format name: frames recognised})"""
    hits = {f.name: 0 for f in FORMATS}
    for frame in frames:
        if frame is None:
            continue
        for f in FORMATS:
            if f.detect(frame, ocr):
                hits[f.name] += 1
                if hits[f.name] >= MIN_HITS:
                    return f, hits
    return None, hits
