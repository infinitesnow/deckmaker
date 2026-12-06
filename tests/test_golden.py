"""Snapshot test: raw extraction of the 90 s clips in tests/data/clips/ must match
expected_cues.json exactly. Any change in extraction shows up here; when a
change is intended, review the diff and run tests/update_golden.py."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from extract_cues import extract  # noqa: E402
from formats import BY_NAME  # noqa: E402
from ocr import make_ocr  # noqa: E402

CLIPS = sorted(p for p in (ROOT / "tests" / "data" / "clips").iterdir() if p.is_dir())


@pytest.fixture(scope="module")
def ocr():
    return make_ocr(4)


@pytest.mark.parametrize("clip", CLIPS, ids=lambda p: p.name)
def test_golden(clip, ocr):
    mkv = clip / "video.mkv"
    if not mkv.exists():
        pytest.skip("missing test media; run tests/fetch_data.py")
    got = extract(mkv, BY_NAME["bottom_band"], ocr)
    want = json.loads((clip / "expected_cues.json").read_text())
    assert got == want
