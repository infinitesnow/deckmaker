import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from ocr import merge_seams


def B(x, x1, t):
    return {"x": x, "x1": x1, "text": t}


@pytest.mark.parametrize("row, want", [
    # one comma read by both boxes (real case, Ao4DU5yfCco)
    ([B(897, 1086, "哦，"), B(1023, 1641, "，那再猜一下")], "哦，那再猜一下"),
    # genuine repeats split across boxes that only touch: kept
    ([B(0, 95, "谢"), B(96, 190, "谢")], "谢谢"),
    ([B(0, 95, "谢"), B(85, 190, "谢")], "谢谢"),
    ([B(0, 300, "好吧..."), B(310, 500, ".走吧")], "好吧....走吧"),
    ([B(0, 100, "你好"), B(200, 300, "你好")], "你好你好"),
    # overlap wide enough to hold the repeat: dropped
    ([B(0, 190, "谢谢"), B(100, 280, "谢你")], "谢谢你"),
    ([B(0, 300, "好吧..."), B(260, 500, ".走吧")], "好吧...走吧"),
])
def test_merge_seams(row, want):
    assert "".join(b["text"] for b in merge_seams(row)) == want
