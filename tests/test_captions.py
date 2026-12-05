"""Cues from typed caption tracks (captions.py) and how classify.py treats
their pinyin. Cases come from the Peppa Pig playlist."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from captions import merge, parse_vtt  # noqa: E402
from classify import apply_review, pinyin_fix  # noqa: E402


def vtt(tmp_path, name, body):
    p = tmp_path / name
    p.write_text("WEBVTT\nKind: captions\nLanguage: zh\n\n" + body, encoding="utf-8")
    return parse_vtt(p)


def test_one_track_with_three_lines(tmp_path):
    cues = vtt(tmp_path, "zh.vtt", "00:00:02.706 --> 00:00:04.921\n"
               "wǒ shì Pèiqí.\n我是佩奇。\nI'm Peppa Pig.\n")
    assert merge({"zh": cues}) == [{"start": 2.706, "end": 4.921, "hanzi": "我是佩奇。",
                                    "pinyin_ocr": "wǒ shì Pèiqí.", "english": "I'm Peppa Pig.",
                                    "conf": 1.0}]


def test_separate_tracks_matched_by_overlap(tmp_path):
    hanzi = vtt(tmp_path, "h.vtt", "00:00:39.138 --> 00:00:47.041\n让爸爸帮你们带上臂圈。\n")
    pinyin = vtt(tmp_path, "p.vtt", "00:00:39.438 --> 00:00:47.041\n"
                 "ràng bàba bāng nǐmen dàishàng bìquān.\n")
    english = vtt(tmp_path, "e.vtt", "00:00:30.000 --> 00:00:39.138\nEveryone is waiting.\n"
                  "00:00:39.138 --> 00:00:47.041\nlet Daddy put on your armbands.\n")
    [c] = merge({"zh-Hans": hanzi, "zh-SG": pinyin, "en-GB": english})
    assert c["pinyin_ocr"] == "ràng bàba bāng nǐmen dàishàng bìquān."
    assert c["english"] == "let Daddy put on your armbands."


def test_vocabulary_note_and_breves(tmp_path):
    [c] = vtt(tmp_path, "zh-CN.vtt", "00:01:41.456 --> 00:01:43.660\n"
              "越来越……：more and more ...\nxiànzài fēng yuè lái yuè dà le.\n"
              "现在风越来越大了。\nThe wind is very strong now!\n")
    assert c["hanzi"] == "现在风越来越大了。"
    [c] = vtt(tmp_path, "zh-Hans.vtt", "00:00:01.000 --> 00:00:02.000\n你好\nnĭ hăo\n")
    assert c["pinyin"] == "nǐ hǎo"


def verdict(**kw):
    return {"text": "ok", "fixed_hanzi": "", "audio": "match", "fixed_pinyin": "",
            "reason": "", "english": ""} | kw


def test_caption_pinyin_typo_fixed():
    c = {"hanzi": "女生组成一个队，", "pinyin_ocr": "nǔshēng zǔchéng yí gè duì,",
         "review": verdict(fixed_pinyin="nǚshēng zǔchéng yí gè duì，")}
    assert pinyin_fix(c, "nǔshēng zǔchéng yí gè duì，", from_caption=True) == "nǚshēng zǔchéng yí gè duì，"


def test_caption_pinyin_rewrite_rejected():
    c = {"hanzi": "全都在这儿了。", "pinyin_ocr": "quán dōu zài zhèr le.",
         "review": verdict(fixed_pinyin="quándōu zài zhèlǐ le。")}  # doesn't read 这儿
    assert pinyin_fix(c, "quán dōu zài zhèr le。", from_caption=True) is None


def test_missing_english_translated():
    out = apply_review({"hanzi": "好吧", "english": ""}, verdict(english="All right."))
    assert out["english"] == "All right." and out["english_translated"]
    out = apply_review({"hanzi": "好吧", "english": "OK then."}, verdict(english="All right."))
    assert out["english"] == "OK then."


def test_audio_mismatch_overruled_by_transcript():
    c = {"hanzi": "佩奇穿上了她的靴子。", "english": "x"}
    out = apply_review(c, verdict(audio="mismatch"), "佩奇穿上了他的靴子。")
    assert out["review"]["audio"] == "match (overruled)"
    out = apply_review(c, verdict(audio="mismatch"), "我们去游泳了。")
    assert out["review"]["audio"] == "mismatch"
