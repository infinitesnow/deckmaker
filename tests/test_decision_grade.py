"""Offline unit tests for src/decision_grade.py and finalize.py decision integration."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import decision_grade as DG  # noqa: E402
import dictionary as D  # noqa: E402
import finalize as F  # noqa: E402
from paths import write_json  # noqa: E402


@pytest.fixture(scope="module")
def dic():
    return D.Dictionary()


def test_build_and_parse_decision_batch():
    cards = [
        ("v1", {"id": "1.00", "hanzi": "我喜欢学中文。", "pinyin": "Wǒ xǐhuan xué Zhōngwén。",
                "english": "I like studying Chinese.", "heard": "我喜欢学中文", "level": 2, "words": []}),
        ("v2", {"id": "5.00", "hanzi": "本来就是这样。", "pinyin": "Běnlái jiù shì zhèyàng。",
                "english": "It was always like this.", "heard": "本来就是这样", "level": 4, "words": []}),
    ]
    req = DG.build_decision_request("d0", cards, include_audio=True)
    assert set(req.questions) == {
        "c1_audio", "c1_grammar", "c1_junk",
        "c2_audio", "c2_grammar", "c2_junk",
    }
    mock_answers = {
        "c1_audio": {"type": "noul", "noul": 0.05},
        "c1_grammar": {"type": "noul", "noul": 0.10},
        "c1_junk": {"type": "noul", "noul": 0.01},
        "c2_audio": {"type": "noul", "noul": 0.82},
        "c2_grammar": {"type": "noul", "noul": 0.91},
        "c2_junk": {"type": "noul", "noul": 0.02},
    }
    parsed = dict(DG.parse_batch_answers(cards, mock_answers, include_audio=True))
    assert parsed["v1"]["needs_audio_check"] is False
    assert parsed["v1"]["needs_grammar"] is False
    assert parsed["v2"]["needs_audio_check"] is True
    assert parsed["v2"]["needs_grammar"] is True
    assert parsed["v2"]["audio_prob"] == 0.82


def test_finalize_applies_decision_overlay(tmp_path, dic):
    vdir = tmp_path / "mc" / "testvid1234"
    (vdir / "passes").mkdir(parents=True)
    write_json(vdir / "cues.json", [
        {"start": 1.0, "end": 3.0, "hanzi": "我喜欢中文。", "pinyin_ocr": "Wǒ xǐhuan Zhōngwén.",
         "english": "I like Chinese.", "conf": 0.99},
    ])
    write_json(vdir / "passes" / "cleanup.json", {
        "1.00": {
            "keys": ["1.00"], "version": 4, "attempt": 1,
            "raw": {"cards": [{
                "hanzi": "我喜欢中文。",
                "pinyin": "Wǒ xǐhuan Zhōngwén。",
                "english": "I like Chinese.",
                "words": [
                    {"w": "我", "entry": "A", "glosses": [1]},
                    {"w": "喜欢", "entry": "A", "glosses": [1]},
                    {"w": "中文", "entry": "A", "glosses": [1]},
                ],
                "needs_grammar": True,  # Haiku over-flagged grammar & audio
                "grammar_focus": "test",
                "flag": "possible minor doubt",
                "flag_fields": ["hanzi"],
            }]},
        }
    })
    # Decision model clears both false-positive flags
    write_json(vdir / "passes" / "decision.json", {
        "1.00": {
            "version": 1, "hanzi": "我喜欢中文。",
            "audio_prob": 0.04, "grammar_prob": 0.08, "junk_prob": 0.01,
            "needs_audio_check": False, "needs_grammar": False, "is_junk": False,
        }
    })
    cards = F.Finalizer(dic).video(vdir)
    assert len(cards) == 1
    assert cards[0]["fail"] is None
    assert cards[0]["flags"] == {}
    assert cards[0]["needs_grammar"] is False
    assert cards[0]["decision"]["audio_prob"] == 0.04

    # When decision flags audio, card gets flagged for audio_check
    write_json(vdir / "passes" / "decision.json", {
        "1.00": {
            "version": 1, "hanzi": "我喜欢中文。",
            "audio_prob": 0.88, "grammar_prob": 0.77, "junk_prob": 0.01,
            "needs_audio_check": True, "needs_grammar": True, "is_junk": False,
        }
    })
    cards2 = F.Finalizer(dic).video(vdir)
    assert "decision" in cards2[0]["flags"]
    assert cards2[0]["needs_grammar"] is True
    assert "flagged" in cards2[0]["fail"]


def test_non_hsk_request_builder_and_dictionary_lookup(dic):
    req = DG.build_non_hsk_request("nh0", [("支流", "tributary", "这条河有很多支流。"), ("这个", "this", "这个很好")])
    assert set(req.questions) == {"w1", "w2"}
    assert req.questions["w1"]["type"] == "choice"
    assert set(req.questions["w1"]["criteria"]) == {"hsk2", "hsk3", "hsk4", "hsk5", "hsk6", "hsk7-9"}
    # resources/non_hsk_levels.json is loaded into Dictionary
    assert dic.word_info("支流")["level"] >= 5
    assert dic.word_info("这个")["level"] == 2
    assert D.level_name(5) == "HSK5"
    assert D.level_name(6) == "HSK6"
    assert D.level_name(7) == "HSK7-9"
    assert D.level_name(D.UNKNOWN) == "HSK7-9"

