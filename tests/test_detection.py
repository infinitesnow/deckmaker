"""Format selection on frames saved from real videos (tests/data/detect/<format>/<id>/).
Frames under 'none' come from layouts no format supports yet."""
import sys
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from formats import select_format, spread_order  # noqa: E402
from ocr import make_ocr  # noqa: E402

DETECT = ROOT / "tests" / "data" / "detect"
VIDEOS = sorted(p for p in DETECT.glob("*/*") if p.is_dir())


@pytest.fixture(scope="module")
def ocr():
    return make_ocr(4)


@pytest.mark.parametrize("video", VIDEOS, ids=lambda p: f"{p.parent.name}-{p.name}")
def test_select_format(video, ocr):
    paths = sorted(video.glob("*.jpg"))
    frames = (cv2.imread(str(paths[i])) for i in spread_order(len(paths)))
    fmt, hits = select_format(frames, ocr)
    expected = None if video.parent.name == "none" else video.parent.name
    assert (fmt.name if fmt else None) == expected, hits
