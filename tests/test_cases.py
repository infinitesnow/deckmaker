"""Past problems, each a short portion of a real video (tests/data/cases.json).

Each clip is extracted with the bottom_band format and classified; 'kept' cues
are the ones classify does not skip. Expectations describe the correct result,
not today's output, so a known failure is marked and flips to a pass when fixed.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dictionary import Dictionary  # noqa: E402
from extract_cues import extract  # noqa: E402
from formats import BY_NAME  # noqa: E402
from ocr import make_ocr  # noqa: E402

TESTDATA = ROOT / "tests" / "data"
CASES = json.loads((TESTDATA / "cases.json").read_text())


@pytest.fixture(scope="module")
def ocr():
    return make_ocr(4)


@pytest.fixture(scope="module")
def dic():
    return Dictionary()


def params():
    for case in CASES:
        marks = [pytest.mark.xfail(reason=case["known_failure"], strict=True)] \
            if "known_failure" in case else []
        yield pytest.param(case, id=case["clip"].split("/")[-1], marks=marks)


@pytest.mark.parametrize("case", list(params()))
def test_case(case, ocr, dic):
    mkv = TESTDATA / case["clip"] / "video.mkv"
    if not mkv.exists():
        pytest.skip("missing test media; run tests/fetch_data.py")
    cues = extract(mkv, BY_NAME["bottom_band"], ocr)
    kept = [c for c in map(dic.filter_cue, cues) if not c["skip"]]
    hanzi = [c["hanzi"] for c in kept]
    english = [c["english"] for c in kept]
    for h in case.get("has", []):
        assert h in hanzi, f"{case['issue']}: missing {h!r}; got {hanzi}"
    for h in case.get("absent", []):
        assert h not in hanzi, f"{case['issue']}: unexpected {h!r}"
    for sub in case.get("absent_substr", []):
        assert not any(sub in h for h in hanzi), f"{case['issue']}: {sub!r} in {hanzi}"
    for e in case.get("english_has", []):
        assert e in english, f"{case['issue']}: missing English {e!r}; got {english}"
    assert len(kept) >= case.get("min_kept", 0), f"{case['issue']}: only {len(kept)} cues"
