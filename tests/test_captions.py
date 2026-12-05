"""Cues from typed caption tracks (captions.py) and how classify.py handles them."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from captions import merge, parse_vtt  # noqa: E402
from classify import Classifier  # noqa: E402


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


def test_caption_pinyin_used_when_consistent():
    cl = Classifier(caption_pinyin=True)
    c = cl.classify_cue({"start": 0.0, "end": 2.0, "hanzi": "我是学生。",
                         "pinyin_ocr": "wǒ shì xuésheng.", "english": "I am a student."})
    assert not c["skip"] and c["pinyin"] == "wǒ shì xuésheng。"
    # Short ms stub cue is skipped
    short = cl.classify_cue({"start": 0.0, "end": 0.05, "hanzi": "我是学生。", "pinyin_ocr": ""})
    assert short["skip"] == "cue too short for a clip"
