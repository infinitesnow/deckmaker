"""Checks applied in code to the reviewer's fixes (classify.py, qa.py).
Each case comes from a real verdict seen while testing the review."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from classify import apply_review, only_homophone_swaps, pinyin_fix  # noqa: E402
from qa import pinyin_fits  # noqa: E402


def verdict(**kw):
    return {"text": "ok", "fixed_hanzi": "", "audio": "match", "fixed_pinyin": "", "reason": ""} | kw


@pytest.mark.parametrize("hanzi,pinyin,ok", [
    ("可能以前的人思想会比较传统", "kěnéng yǐqián de rén sīxiǎng bǐjiào chuántǒng", False),  # dropped huì
    ("我觉得", "wǒ juéde tā", False),                                                     # extra syllable
    ("为什么？", "wèishéme？", False),                                                     # not a dictionary reading
    ("还得要征求一下他的意见是吧？对", "hái děi yào zhēngqiú yīxià tā de yìjiàn shì ba？ duì", True),
    ("它上升到了40%。", "tā shàngshēng dào le bǎifēnzhī sìshí。", True),                  # digits spelled out
    ("看！还有一个boring的人在那里", "kàn！ hái yǒu yīgè boring de rén zài nàlǐ", True),   # Latin word
    ("这不算，每个人都有发现美的眼睛嘛。", "zhè bùsuàn， měige rén dōu yǒu fāxiàn měide yǎnjing ma。", True),
])
def test_pinyin_fits(hanzi, pinyin, ok):
    assert pinyin_fits(hanzi, pinyin) == ok


def test_noop_fix_is_ok():
    c = {"hanzi": "这个已经就是出轨了，其实", "pinyin_ocr": "Zhège yǐjīng jiùshì chūguǐ le, qíshí"}
    assert apply_review(c, verdict(text="fix", fixed_hanzi=c["hanzi"]))["review"]["text"] == "ok"


def test_fix_against_onscreen_pinyin_rejected():
    c = {"hanzi": "一来了舍不得走吧？", "pinyin_ocr": "Yī lái le shěbude zǒu ba?"}
    out = apply_review(c, verdict(text="fix", fixed_hanzi="你来了舍不得走吧？"))
    assert out["review"]["text"] == "fix rejected" and out["hanzi"] == c["hanzi"]


@pytest.mark.parametrize("old,new", [("可能她们从小就灌输", "可能他们从小就灌输"),
                                     ("就会开放地让他们自由", "就会开放的让他们自由")])
def test_homophone_swap_rejected(old, new):
    assert only_homophone_swaps(old, new)
    out = apply_review({"hanzi": old, "pinyin_ocr": ""}, verdict(text="fix", fixed_hanzi=new))
    assert out["review"]["text"] == "fix rejected" and out["hanzi"] == old


def test_real_fix_applied():
    c = {"hanzi": "或者在手机上暖昧算不算？", "pinyin_ocr": "huòzhě zài shǒujī shang àimèi suàn bùsuàn?"}
    out = apply_review(c, verdict(text="fix", fixed_hanzi="或者在手机上暧昧算不算？"))
    assert out["hanzi"] == "或者在手机上暧昧算不算？" and out["hanzi_ocr"] == c["hanzi"]


def test_pinyin_fix_keeps_card_format():
    c = {"hanzi": "它上升到了40%。", "pinyin_ocr": "",
         "review": verdict(fixed_pinyin="Tā shàngshēng dào le bǎifēnzhī sìshí.")}
    assert pinyin_fix(c, "tā shàngshēng dào le 40%。") == "tā shàngshēng dào le bǎifēnzhī sìshí。"
