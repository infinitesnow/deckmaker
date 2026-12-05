"""Offline unit tests for pinyin, dictionary, card restructuring, cleanup
validation, audio_check guards, finalize assembly, and deck rendering."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import build_deck as BD  # noqa: E402
import cards as C  # noqa: E402
import dictionary as D  # noqa: E402
import pinyin as P  # noqa: E402
from classify import Classifier  # noqa: E402
from finalize import Finalizer  # noqa: E402
from paths import cue_key  # noqa: E402


@pytest.fixture(scope="module")
def dic():
    return D.Dictionary()


@pytest.fixture(scope="module")
def cl(dic):
    return Classifier(dic=dic)


def src(*hanzi, start=0.0):
    out, t = [], start
    for h in hanzi:
        out.append({"start": t, "end": t + 1.5, "hanzi": h, "english": "x", "pinyin": "",
                    "words": [], "level": 2})
        t += 1.5
    return out


def _answer(hanzi, words, pinyin="wǒ yào zǒu。", english="x"):
    return {"cards": [{"hanzi": hanzi, "pinyin": pinyin, "english": english, "words": words,
                       "needs_grammar": False, "grammar_focus": "", "flag": "", "flag_fields": []}]}


# ---------------------------------------------------------------- pinyin
def test_tone_marks():
    assert P.numeric_to_marks("Bei3 jing1") == "běijīng"
    assert P.numeric_to_marks("nu:3 er2") == "nǚ'ér"
    assert P.numeric_to_marks("liu4") == "liù"
    assert P.numeric_to_marks("gui4") == "guì"
    assert P.numeric_to_marks("guo4 lai5") == "guòlai"


@pytest.mark.parametrize("hanzi,pinyin,ok", [
    ("可能以前的人思想会比较传统", "kěnéng yǐqián de rén sīxiǎng bǐjiào chuántǒng", False),
    ("我觉得", "wǒ juéde tā", False),
    ("为什么？", "wèishéme？", False),
    ("还得要征求一下他的意见是吧？对", "hái děi yào zhēngqiú yīxià tā de yìjiàn shì ba？ duì", True),
    ("它上升到了40%。", "tā shàngshēng dào le bǎifēnzhī sìshí。", True),
    ("看！还有一个boring的人在那里", "kàn！ hái yǒu yīgè boring de rén zài nàlǐ", True),
    ("这不算，每个人都有发现美的眼睛嘛。", "zhè bùsuàn， měige rén dōu yǒu fāxiàn měide yǎnjing ma。", True),
])
def test_pinyin_fits(hanzi, pinyin, ok):
    assert P.pinyin_fits(hanzi, pinyin) == ok


def test_align_erhua_and_spoken_variants(dic):
    al = P.align("哪儿好玩儿", "nǎr hǎo wánr")
    assert al is not None and len(al) == 5
    assert P.reading_mismatches("zhèige", [dic.word("这个", 0, [0])]) == []


def test_reading_mismatch(dic):
    words = [dic.word("我", 0, [0]), dic.word("得", 3, [0]), dic.word("走", 0, [0])]
    assert [m[0] for m in P.reading_mismatches("wǒ de zǒu", words)] == ["得"]
    assert P.reading_mismatches("wǒ děi zǒu", words) == []


# ---------------------------------------------------------------- pieces & windows
def test_map_pieces_merge_and_split():
    sources = [("1", "对你来说就没有太多的压力。对！"), ("2", "那安全问题呢？")]
    got = C.map_pieces(sources, ["对你来说就没有太多的压力。", "对！那安全问题呢"])
    assert got == [[("1", 0, 12)], [("1", 12, 13), ("2", 0, 6)]]
    assert C.map_pieces(sources, ["对你来说就没有太多的压力对", "那安全问题呢"]) is not None
    assert C.map_pieces(sources, ["对你来说就没有太大的压力。对！", "那安全问题呢？"]) is None
    assert C.map_pieces(sources, ["对你来说就没有太多的压力。对！"]) is None


def test_short_tail_cut_undone():
    s = {"1": {"hanzi": "对你来说就没有太多的压力。对！"}}
    assert C.short_cuts([[("1", 0, 12)], [("1", 12, 13)]], s) == {0}
    s = {"1": {"hanzi": "我觉得挺好的。你觉得怎么样？"}}
    assert C.short_cuts([[("1", 0, 6)], [("1", 6, 12)]], s) == set()


def test_piece_text_strips_pipe_at_split_boundary():
    h = "你喜欢吃什么？|我喜欢吃面条。"
    assert C.piece_text(h, 0, 6) == "你喜欢吃什么？"
    assert C.piece_text(h, 6, 12) == "我喜欢吃面条。"
    # Unsplit card keeps '|' so finalize fails it.
    assert C.piece_text("对|我！", 0, 2) == "对|我！"


def test_windows_cut_on_scene_and_max():
    cs = src(*["你好。"] * 30)
    ws = C.windows(cs)
    assert all(len(w) <= 12 for w in ws) and sum(map(len, ws)) == 30
    cs[2]["end"] = cs[3]["start"] - 5
    assert C.windows(cs)[0][-1] is cs[2]


# ---------------------------------------------------------------- dictionary & classify
def test_invalid_entry_falls_back_and_blank_respected(dic):
    w = dic.word("说", 99, [42])
    assert w["entry"] == 0 and w["glosses"]
    blank = dic.word("说", D.BLANK_ENTRY, [])
    assert blank["entry"] == D.BLANK_ENTRY and blank["gloss"] == ""


def test_name_entry_works_even_for_dictionary_words(dic):
    # 油管 is in CC-CEDICT ("oil pipe"), but NAME marks it as a brand (YouTube).
    row = dic.word("油管", *dic.parse_choice("NAME", []))
    assert row["is_name"] and row["level"] == 0 and row["gloss"] == "(name)"


def test_classify_names_and_erhua(cl):
    out = cl.classify_cue({"start": 0, "end": 1, "hanzi": "我去过北京。", "pinyin_ocr": ""})
    bj = next(w for w in out["words"] if w["word"] == "北京")
    assert bj["is_name"] and bj["level"] > 0 and not out["has_name"]
    out = cl.classify_cue({"start": 0, "end": 1, "hanzi": "天呐，好多点儿。", "pinyin_ocr": ""})
    assert out["level"] < 99


# ---------------------------------------------------------------- cleanup validation
def test_build_window_specs_keeps_text(dic):
    w = src("这个包呢，老板刚开始给我们的价格", "是两百三十块港币。")
    by_key = {cue_key(c): c for c in w}
    good = _answer(
        "这个包呢，老板刚开始给我们的价格是两百三十块港币。", [],
        pinyin="zhège bāo ne， lǎobǎn gāng kāishǐ gěi wǒmen de jiàgé shì liǎngbǎi sānshí kuài gǎngbì。",
        english="Initially the boss offered 230 HK dollars for this bag.",
    )
    specs, notes = C.build_window_specs(w, good, dic, by_key)
    assert len(specs) == 1 and len(specs[0]["pieces"]) == 2 and not notes
    assert specs[0]["words"] and specs[0]["pinyin"]
    bad = _answer("这个包呢老板给我们的价格是两百三十块港币", [])
    specs, notes = C.build_window_specs(w, bad, dic, by_key)
    assert len(specs) == 2 and "text mismatch" in notes[0] and specs[0]["failed"]


def test_pick_problems_all_v2_checks(dic):
    w = src("我要走。")
    letter = lambda word, pron: D.LETTERS[[p for p, _ in dic.candidates(word)].index(pron)]
    ok = [
        {"w": "我", "entry": "A", "glosses": [1]},
        {"w": "要", "entry": letter("要", "yào"), "glosses": [1]},
        {"w": "走", "entry": "A", "glosses": [1]},
    ]
    assert C.pick_problems(w, _answer("我要走。", ok), dic) == []
    # Mismatched reading against Haiku's pinyin
    yao = [dict(ok[1], entry=letter("要", "yāo"))]
    assert "reads yào" in C.pick_problems(w, _answer("我要走。", [ok[0], *yao, ok[2]]), dic)[0]
    # Invalid letter / gloss / blank entry / changed text
    assert "no entry F" in C.pick_problems(w, _answer("我要走。", [dict(ok[0], entry="F"), *ok[1:]]), dic)[0]
    assert "glosses 1-" in C.pick_problems(w, _answer("我要走。", [dict(ok[0], glosses=[40]), *ok[1:]]), dic)[0]
    assert "no entry chosen" in C.pick_problems(w, _answer("我要走。", [dict(ok[0], entry=""), *ok[1:]]), dic)[0]
    assert "unchanged" in C.pick_problems(w, _answer("我想走。", ok), dic)[0]
    # Fix #5: Haiku pinyin missing or doesn't fit hanzi
    assert "pinyin must not be empty" in C.pick_problems(w, _answer("我要走。", ok, pinyin=""), dic)[0]
    assert "doesn't read the hanzi" in C.pick_problems(w, _answer("我要走。", ok, pinyin="wǒ zǒu。"), dic)[0]
    # Fix #2: '|' speaker separator in hanzi or English
    assert "'|'" in C.pick_problems(w, _answer("我要走。", ok, english="I | go."), dic)[0]
    # Fix #6: too many glosses (>3)
    w_de = src("我的。")
    de_ok = [{"w": "我", "entry": "A", "glosses": [1]}, {"w": "的", "entry": "A", "glosses": [1, 2, 3, 4]}]
    assert "1-2 senses" in C.pick_problems(w_de, _answer("我的。", de_ok, pinyin="wǒ de。"), dic)[0]
    # After re-ask (allow_blank_entry=True), deliberate '' is not flagged; invalid letter 'F' still is.
    by_key = {cue_key(c): c for c in w}
    specs, _ = C.build_window_specs(w, _answer("我要走。", [dict(ok[0], entry=""), *ok[1:]]), dic, by_key,
                                    allow_blank_entry=True)
    assert not specs[0]["flag"]
    specs, _ = C.build_window_specs(w, _answer("我要走。", [dict(ok[0], entry="F"), *ok[1:]]), dic, by_key,
                                    allow_blank_entry=True)
    assert "no valid dictionary pick for 我" in specs[0]["flag"]


def test_glued_words_and_unlisted_names(dic):
    assert set(dic.glued("几张")) >= {"几", "张"} and dic.glued("文件") == [] and dic.glued("张") == []
    w = src("要几张？")
    letter = lambda word, pron: D.LETTERS[[p for p, _ in dic.candidates(word)].index(pron)]
    yao = {"w": "要", "entry": letter("要", "yào"), "glosses": [1]}
    glued = [yao, {"w": "几张", "entry": "", "glosses": []}]
    assert "split it into dictionary words" in C.pick_problems(
        w, _answer("要几张？", glued, pinyin="yào jǐ zhāng？"), dic)[0]
    split = [yao, {"w": "几", "entry": letter("几", "jǐ"), "glosses": [1]},
             {"w": "张", "entry": "A", "glosses": [1]}]
    assert C.pick_problems(w, _answer("要几张？", split, pinyin="yào jǐ zhāng？"), dic) == []
    assert dic.word("几张", -1, [])["gloss"] == ""

    w_nm = src("吴亦凡说。")
    say = {"w": "说", "entry": letter("说", "shuō"), "glosses": [1]}
    if not dic.candidates("吴亦凡"):
        assert "NAME" in C.pick_problems(
            w_nm, _answer("吴亦凡说。", [{"w": "吴亦凡", "entry": "", "glosses": []}, say],
                          pinyin="Wú Yìfán shuō。"), dic)[0]
        assert C.pick_problems(
            w_nm, _answer("吴亦凡说。", [{"w": "吴亦凡", "entry": "NAME", "glosses": []}, say],
                          pinyin="Wú Yìfán shuō。"), dic) == []


# ---------------------------------------------------------------- finalize & audio guards
def test_card_checks_out_or_fails(dic):
    letter = lambda word, pron: [p for p, _ in dic.candidates(word)].index(pron)
    words = [dic.word("我", 0, [0]), dic.word("要", letter("要", "yào"), [0]), dic.word("走", 0, [0])]
    card = {"hanzi": "我要走。", "pinyin": "wǒ yào zǒu。", "english": "I'm leaving.", "words": words, "flags": {}}
    check = lambda c, spec={}, fix=None: Finalizer.problems(c, spec, fix)
    assert check(card) == []
    assert "not checked against the audio" in check(dict(card, flags={"model": "?"}))[0]
    assert check(dict(card, flags={"model": "?"}), fix={"fumbled": False}) == []
    assert "gave up" in check(card, fix={"fumbled": True, "reason": "other speech"})[0]
    assert "kept changing" in check(card, {"failed": "the text model kept changing the text"})[0]
    assert "'|'" in check(dict(card, hanzi="对|我！"))[0]
    assert "audio change without a reason" in check(dict(card, audio_bad_reason=True))[0]
    assert "readings differ" in check(dict(card, pinyin="wǒ yāo zǒu。"))[0]
    assert "spell" in check(dict(card, words=words[:2]))[0]
    assert "no English" in check(dict(card, english=" "))[0]
    assert check(dict(card, words=[*words[:2], dict(words[2], entry=-1, glosses=[])])) == []


def test_apply_audio_reason_and_fumbled_and_hanzi_without_pinyin(dic):
    fin = Finalizer(dic)
    words = dic.default_words("我要走。")
    base = lambda: {"notes": [], "flag_fields": [], "audio_ok": True}

    # Fix #3: change with one-word reason "ok" is rejected and flagged as audio_bad_reason
    c = base()
    h, p, e, _ = fin.apply_audio(c, {"audio": "match", "hanzi": "我想走。", "pinyin": "",
                                     "fumbled": False, "reason": "ok"}, "我要走。", "wǒ yào zǒu。", "x", words)
    assert h == "我要走。" and c["audio_bad_reason"]

    # Fumbled card returns early and does NOT request Haiku recheck
    c = base()
    fin.apply_audio(c, {"audio": "mismatch", "hanzi": "我想走。", "pinyin": "",
                        "fumbled": True, "reason": "other speech"}, "我要走。", "wǒ yào zǒu。", "x", words)
    assert not c.get("needs_recheck") and not c["audio_ok"]

    # Valid hanzi fix with empty pinyin regenerates temporary pinyin and triggers Haiku recheck
    c = base()
    h, p, e, _ = fin.apply_audio(c, {"audio": "match", "hanzi": "我想走。", "pinyin": "",
                                     "fumbled": False, "reason": "speaker clearly says xiang"},
                                 "我要走。", "wǒ yào zǒu。", "x", words)
    assert h == "我想走。" and P.pinyin_fits(h, p) and c["hanzi_orig"] == "我要走。" and c["needs_recheck"]


# ---------------------------------------------------------------- deck rendering
def test_mark_names_does_not_nest_spans():
    card = {"hanzi": "小猪佩奇和佩奇",
            "words": [{"word": "小猪佩奇", "is_name": True}, {"word": "佩奇", "is_name": True}]}
    assert BD.mark_names(card) == "<span class='name'>小猪佩奇</span>和<span class='name'>佩奇</span>"
