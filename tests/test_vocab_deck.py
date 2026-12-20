"""Offline unit tests for src/vocab_deck.py (multi-example vocab cards)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import dictionary as D  # noqa: E402
import vocab_deck as V  # noqa: E402


@pytest.fixture(scope="module")
def dic():
    return D.Dictionary(names={"沈念": "(name)", "赵主管": "(name)"})


def test_parse_video_id():
    assert V.parse_video_id("yNlicdjVdN8") == "yNlicdjVdN8"
    assert V.parse_video_id("https://www.youtube.com/watch?v=yNlicdjVdN8&t=30s") == "yNlicdjVdN8"
    assert V.parse_video_id("https://youtu.be/yNlicdjVdN8") == "yNlicdjVdN8"
    assert V.parse_video_id("https://www.youtube.com/shorts/yNlicdjVdN8") == "yNlicdjVdN8"
    with pytest.raises(ValueError):
        V.parse_video_id("not-a-youtube-url")


def test_merge_vtt_cues_and_windows():
    raw = [
        {"start": 10.0, "end": 11.2, "hanzi": "赵主管我已经在公司"},
        {"start": 11.3, "end": 12.6, "hanzi": "做了6年法语翻译了"},
        {"start": 12.7, "end": 13.5, "hanzi": "做了6年法语翻译了"},
        {"start": 20.0, "end": 21.5, "hanzi": "合同条款确认好了吗"},
    ]
    cues = V.merge_vtt_cues(raw)
    assert len(cues) == 3
    assert cues[1]["end"] == 13.5
    assert V.build_window(cues, 1) == [0, 1]
    assert V.build_window(cues, 2) == [2]


def test_multi_example_pick_annotate_and_build(tmp_path, dic):
    cues = [
        {"start": 38.3, "end": 40.2, "hanzi": "赵主管我已经在公司", "conf": 1.0},
        {"start": 40.3, "end": 41.6, "hanzi": "做了六年法语翻译了", "conf": 1.0},
        {"start": 86.5, "end": 87.8, "hanzi": "项目部等着要翻译件", "conf": 1.0},
    ]
    asr = {
        "38.30": "赵主管我已经在公司",
        "40.30": "做了六年法语翻译了",
        "86.50": "项目部等着要翻译件",
    }
    occs = V.find_occurrences("翻译", cues, asr, max_occs=5)
    assert len(occs) == 2

    # Build expected pick referencing both occurrences
    occ_by_start = {o["cues"][0]["start"]: i + 1 for i, o in enumerate(occs)}
    o1 = occ_by_start[38.3]
    o2 = occ_by_start[86.5]
    good_pick = {"examples": [
        {"occ": o1, "start_cue": 0, "end_cue": 1,
         "hanzi": "赵主管，我已经在公司做了六年法语翻译了。", "reason": ""},
        {"occ": o2, "start_cue": 0, "end_cue": 0,
         "hanzi": "项目部等着要翻译件。", "reason": ""},
    ]}
    probs, valid = V.validate_pick_multi("翻译", occs, good_pick, asr=asr)
    assert probs == [] and len(valid) == 2

    # Missing target word is caught
    bad_pick = {"examples": [
        {"occ": o2, "start_cue": 0, "end_cue": 0, "hanzi": "项目部等着要文件。", "reason": ""}
    ]}
    probs2, valid2 = V.validate_pick_multi("翻译", occs, bad_pick, asr=asr)
    assert any("must contain" in p for p in probs2) and valid2 == []

    # Empty examples array is valid (word dropped cleanly)
    probs3, valid3 = V.validate_pick_multi("翻译", occs, {"examples": []}, asr=asr)
    assert probs3 == [] and valid3 == []

    # End-to-end finalize + multi-example deck build
    vdir = tmp_path / "yNlicdjVdN8"
    (vdir / "passes").mkdir(parents=True)
    V.write_json(vdir / "passes" / "pick.json", {
        "翻译": {"version": V.PICK_VERSION, "attempt": 1, "raw": good_pick}
    })
    s1 = "赵主管，我已经在公司做了六年法语翻译了。"
    s2 = "项目部等着要翻译件。"
    sid1, sid2 = V._sent_id(s1), V._sent_id(s2)
    ann_raw = {"cards": [
        {
            "i": 1,
            "fixed_pinyin": "Zhào Zhǔguǎn， wǒ yǐjīng zài gōngsī zuò le liù nián Fǎyǔ fānyì le。",
            "english": "Manager Zhao, I've already worked as a French translator at this company for six years.",
            "words": [
                {"w": "赵主管", "entry": "NAME", "glosses": []},
                {"w": "我", "entry": "A", "glosses": [1]},
                {"w": "已经", "entry": "A", "glosses": [1]},
                {"w": "在", "entry": "A", "glosses": [1]},
                {"w": "公司", "entry": "A", "glosses": [1]},
                {"w": "做", "entry": "A", "glosses": [1]},
                {"w": "了", "entry": "A", "glosses": [1]},
                {"w": "六", "entry": "A", "glosses": [1]},
                {"w": "年", "entry": "A", "glosses": [1]},
                {"w": "法语", "entry": "A", "glosses": [1]},
                {"w": "翻译", "entry": "A", "glosses": [1]},
                {"w": "了", "entry": "A", "glosses": [1]},
            ],
            "needs_grammar": False,
            "grammar_focus": "",
        },
        {
            "i": 2,
            "fixed_pinyin": "Xiàngmùbù děngzhe yào fānyì jiàn。",
            "english": "The project department is waiting for the translated document.",
            "words": [
                {"w": "项目", "entry": "A", "glosses": [1]},
                {"w": "部", "entry": "A", "glosses": [2]},
                {"w": "等", "entry": "A", "glosses": [3]},
                {"w": "着", "entry": "C", "glosses": [1]},
                {"w": "要", "entry": "B", "glosses": [1]},
                {"w": "翻译", "entry": "A", "glosses": [1]},
                {"w": "件", "entry": "A", "glosses": [1]},
            ],
            "needs_grammar": False,
            "grammar_focus": "",
        },
    ]}
    V.write_json(vdir / "passes" / "annotate.json", {
        sid1: {"keys": [sid1, sid2], "version": V.ANNOTATE_VERSION, "attempt": 1, "raw": ann_raw}
    })
    cards, sent_items, _ = V.finalize_vocab(vdir, [("翻译", 155)], cues, asr, dic)
    assert len(sent_items) == 2
    assert len(cards) == 1 and cards[0]["fail"] is None and len(cards[0]["examples"]) == 2
    # Target highlighting doesn't break <span class='name'> tags
    hl = V._highlight_target("<span class='name'>赵主管</span>，法语翻译。", "翻译")
    assert "<span class='name'>赵主管</span>" in hl and "<span class='hl'>翻译</span>" in hl
    out = V.build_vocab_package(vdir, cards, "test_drama", "Test Drama", tmp_path / "test_drama.apkg")
    assert out.exists() and out.stat().st_size > 0


def test_decision_prefilter_request_builders():
    req = V.build_filter_decision_req("f0", [("翻译", 155), ("沈念", 64)], {"翻译": ["法语翻译"], "沈念": ["沈念你好"]})
    assert set(req.questions) == {"w1", "w2"}
    assert req.questions["w1"]["type"] == "choice"
    assert set(req.questions["w1"]["criteria"]) == {"keep", "name", "skip"}

    occ = {"center": 0, "indices": [0], "cues": [{"start": 10.0, "end": 12.0, "hanzi": "法语翻译很重要"}]}
    oreq = V.build_occ_grade_req("g0", [("翻译", occ)], {"10.00": "法语翻译很重要"})
    assert set(oreq.questions) == {"o1"}
    assert oreq.questions["o1"]["type"] == "noul"


def test_dark_mode_exact_hsk_distinct_counts_and_dict_only(dic):
    # Dark mode CSS rules present
    assert ".nightMode .hl" in V.VOCAB_CSS
    assert ".nightMode .target-word" in V.VOCAB_CSS
    assert ".nightMode table.breakdown tr.target" in V.VOCAB_CSS

    # Exact HSK lookup avoids fake character decomposition
    assert dic.exact_hsk_level("翻译") == 4
    assert dic.exact_hsk_level("支流") == D.UNKNOWN
    assert dic.exact_hsk_level("事务部") == D.UNKNOWN

    # Repeats in the same sentence (<5s apart) count as 1; non-dict splits excluded
    cues = [
        {"start": 10.0, "end": 12.0, "hanzi": "合同就是合同，事务部管不了"},
        {"start": 12.5, "end": 14.0, "hanzi": "事务部和合同"},  # <5s from 10.0 -> still 1
        {"start": 30.0, "end": 32.0, "hanzi": "签这份合同吧，事务部批准了"},  # >=5s -> count 2
    ]
    ranked, _ = V.count_candidate_words(cues, dic, min_count=2, dict_only=True)
    words = dict(ranked)
    assert words.get("合同") == 2
    assert "事务部" not in words
    assert words.get("事务") == 2  # decomposed from 事务部!


