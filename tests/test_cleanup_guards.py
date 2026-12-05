"""Code checks of the cleanup pass (cards.py, cleanup.check_window,
finalize.apply_audio) and the classify fixes that came with it. Offline."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import cards as C  # noqa: E402
from classify import Classifier, numeric_to_marks  # noqa: E402


@pytest.fixture(scope="module")
def cl():
    return Classifier()


@pytest.fixture(scope="module")
def dic(cl):
    return C.Dictionary(cl)


def src(*hanzi, start=0.0):
    out, t = [], start
    for h in hanzi:
        out.append({"start": t, "end": t + 1.5, "hanzi": h, "english": "x", "pinyin": "",
                    "words": [], "level": 2})
        t += 1.5
    return out


def test_tone_marks():
    assert numeric_to_marks("Bei3 jing1") == "běijīng"
    assert numeric_to_marks("nu:3 er2") == "nǚ'ér"
    assert numeric_to_marks("liu4") == "liù"
    assert numeric_to_marks("gui4") == "guì"
    assert numeric_to_marks("guo4 lai5") == "guòlai"


def test_map_pieces_merge_and_split():
    sources = [("1", "对你来说就没有太多的压力。对！"), ("2", "那安全问题呢？")]
    got = C.map_pieces(sources, ["对你来说就没有太多的压力。", "对！那安全问题呢"])
    assert got == [[("1", 0, 12)], [("1", 12, 13), ("2", 0, 6)]]
    # punctuation may differ, characters may not
    assert C.map_pieces(sources, ["对你来说就没有太多的压力对", "那安全问题呢"]) is not None
    assert C.map_pieces(sources, ["对你来说就没有太大的压力。对！", "那安全问题呢？"]) is None
    assert C.map_pieces(sources, ["对你来说就没有太多的压力。对！"]) is None  # dropped a card


def test_short_tail_cut_undone():
    s = {"1": {"hanzi": "对你来说就没有太多的压力。对！"}}
    pieces = [[("1", 0, 12)], [("1", 12, 13)]]
    assert C.short_cuts(pieces, s) == {0}
    s = {"1": {"hanzi": "我觉得挺好的。你觉得怎么样？"}}
    assert C.short_cuts([[("1", 0, 6)], [("1", 6, 12)]], s) == set()


def test_split_pinyin_and_erhua():
    head, tail = C.split_pinyin("对你来说就没有太多的压力。对！",
                                "duì nǐ lái shuō jiù méiyǒu tài duō de yālì。duì！", 12)
    assert head.endswith("yālì。") and tail == "duì！"
    al = C.align("哪儿好玩儿", "nǎr hǎo wánr")
    assert al is not None and len(al) == 5


def test_reading_mismatch(dic):
    words = [dic.word("我", 0, [0]), dic.word("得", 3, [0]), dic.word("走", 0, [0])]
    # entry 3 of 得 is děi (must); a card read 'de' is flagged
    assert [m[0] for m in C.reading_mismatches("wǒ de zǒu", words)] == ["得"]
    assert C.reading_mismatches("wǒ děi zǒu", words) == []


def test_invalid_entry_falls_back(dic):
    w = dic.word("说", 99, [42])
    assert w["entry"] == 0 and w["glosses"]


def test_windows_cut_on_scene_and_max():
    cs = src(*["你好。"] * 30)
    ws = C.windows(cs)
    assert all(len(w) <= 12 for w in ws) and sum(map(len, ws)) == 30
    cs[2]["end"] = cs[3]["start"] - 5  # a long silence ends a window
    assert C.windows(cs)[0][-1] is cs[2]


def test_check_window_keeps_text(dic):
    from cleanup import check_window, key
    w = src("这个包呢，老板刚开始给我们的价格", "是两百三十块港币。")
    by_key = {key(c): c for c in w}
    good = {"cards": [{"hanzi": "这个包呢，老板刚开始给我们的价格是两百三十块港币。",
                       "english": "Initially the boss offered 230 HK dollars for this bag.",
                       "words": [], "needs_grammar": False, "grammar_focus": "",
                       "flag": "", "flag_fields": []}]}
    specs, notes = check_window(w, good, dic, by_key)
    assert len(specs) == 1 and len(specs[0]["pieces"]) == 2 and not notes
    assert specs[0]["words"]  # default split filled in
    bad = {"cards": [dict(good["cards"][0], hanzi="这个包呢老板给我们的价格是两百三十块港币")]}
    specs, notes = check_window(w, bad, dic, by_key)
    assert len(specs) == 2 and "text mismatch" in notes[0]


def test_homophone_classify_names(cl):
    out = cl.classify_cue({"start": 0, "end": 1, "hanzi": "我去过北京。", "pinyin_ocr": ""})
    bj = next(w for w in out["words"] if w["word"] == "北京")
    assert bj["is_name"] and bj["level"] > 0 and not out["has_name"]
    out = cl.classify_cue({"start": 0, "end": 1, "hanzi": "天呐，好多点儿。", "pinyin_ocr": ""})
    assert out["level"] < 99


def test_spoken_variants(dic):
    # 这个 read zhèige (caption spelling) is the same reading, not a mismatch
    assert C.reading_mismatches("zhèige", [dic.word("这个", 0, [0])]) == []


def _answer(hanzi, words):
    return {"cards": [{"hanzi": hanzi, "english": "x", "words": words, "needs_grammar": False,
                       "grammar_focus": "", "flag": "", "flag_fields": []}]}


def test_pick_problems(dic):
    from cleanup import pick_problems, check_window, key
    w = src("我要走。")
    w[0]["pinyin"] = "wǒ yào zǒu。"
    letter = lambda word, pron: C.LETTERS[[p for p, _ in dic.candidates(word)].index(pron)]
    ok = [{"w": "我", "entry": "A", "glosses": [1]}, {"w": "要", "entry": letter("要", "yào"), "glosses": [1]},
          {"w": "走", "entry": "A", "glosses": [1]}]
    assert pick_problems(w, _answer("我要走。", ok), dic) == []
    # the yāo entry for a card read yào: asked again, not corrected in code
    yao = [dict(ok[1], entry=letter("要", "yāo"))]
    assert "reads yào" in pick_problems(w, _answer("我要走。", [ok[0], *yao, ok[2]]), dic)[0]
    # a letter / gloss that doesn't exist, "" for a listed word, changed text
    assert "no entry F" in pick_problems(w, _answer("我要走。", [dict(ok[0], entry="F"), *ok[1:]]), dic)[0]
    assert "glosses 1-" in pick_problems(w, _answer("我要走。", [dict(ok[0], glosses=[40]), *ok[1:]]), dic)[0]
    assert "no entry chosen" in pick_problems(w, _answer("我要走。", [dict(ok[0], entry=""), *ok[1:]]), dic)[0]
    assert "unchanged" in pick_problems(w, _answer("我想走。", ok), dic)[0]
    # still invalid after the re-ask: the card is flagged, never silently fixed
    specs, _ = check_window(w, _answer("我要走。", [dict(ok[0], entry="F"), *ok[1:]]), dic,
                            {key(c): c for c in w})
    assert "no valid dictionary pick for 我" in specs[0]["flag"] and "words" in specs[0]["flag_fields"]
