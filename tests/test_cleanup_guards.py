"""Offline unit tests for pinyin, dictionary, piece mapping, cleanup validation,
audio_check guards, finalize assembly, and deck rendering."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import build_deck as BD  # noqa: E402
import dictionary as D  # noqa: E402
import finalize as F  # noqa: E402
import pinyin as P  # noqa: E402


@pytest.fixture(scope="module")
def dic():
    return D.Dictionary()


def src(*hanzi, start=0.0):
    out, t = [], start
    for h in hanzi:
        out.append({"start": t, "end": t + 1.5, "hanzi": h, "english": "x", "words": [], "level": 2})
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
    assert P.fullwidth("wǒ shì xuésheng.") == "wǒ shì xuésheng。"
    assert P.fullwidth("mandarincorner.org.") == "mandarincorner.org。"
    assert P.fullwidth("hǎo ba...") == "hǎo ba..."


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


def test_align_erhua_english_and_spoken_variants(dic):
    al = P.align("哪儿好玩儿", "nǎr hǎo wánr")
    assert al is not None and len(al) == 5
    # Embedded English words that look like pinyin ("man", "fun") are skipped cleanly
    al_en = P.align("他很fun很man", "tā hěn fun hěn man")
    assert al_en is not None and len(al_en) == 3
    assert P.reading_mismatches("zhèige", [dic.word("这个", "A", [1])]) == []


def test_reading_mismatch(dic):
    words = [dic.word("我", "A", [1]), dic.word("得", "D", [1]), dic.word("走", "A", [1])]
    assert [m[0] for m in P.reading_mismatches("wǒ de zǒu", words)] == ["得"]
    assert P.reading_mismatches("wǒ děi zǒu", words) == []


# ---------------------------------------------------------------- pieces & windows
def test_map_pieces_and_pipe_trimming():
    sources = [("1", "对你来说就没有太多的压力。对！"), ("2", "那安全问题呢？")]
    got = F.map_pieces(sources, ["对你来说就没有太多的压力。", "对！那安全问题呢"])
    assert got == [[("1", 0, 12)], [("1", 12, 13), ("2", 0, 6)]]
    assert F.map_pieces(sources, ["对你来说就没有太大的压力。对！", "那安全问题呢？"]) is None
    assert F.piece_text("你喜欢吃什么？|我喜欢吃面条。", 0, 6) == "你喜欢吃什么？"
    assert F.piece_text("你喜欢吃什么？|我喜欢吃面条。", 6, 12) == "我喜欢吃面条。"
    assert F.piece_text("对|我！", 0, 2) == "对|我！"
    assert F.piece_text("《红楼梦》很好", 0, 5) == "《红楼梦》很好"


def test_windows_cut_on_scene_and_max():
    cs = src(*["你好。"] * 30)
    ws = F.windows(cs)
    assert all(len(w) <= 12 for w in ws) and sum(map(len, ws)) == 30
    cs[2]["end"] = cs[3]["start"] - 5
    assert F.windows(cs)[0][-1] is cs[2]


# ---------------------------------------------------------------- dictionary
def test_dictionary_entries_blank_and_name(dic):
    w = dic.word("说", "Z", [42])
    assert w["entry"] == "A" and w["glosses"]
    blank = dic.word("说", "", [])
    assert blank["entry"] == "" and blank["gloss"] == ""
    # NAME works even on a CC-CEDICT word (油管 -> YouTube)
    brand = dic.word("油管", "NAME", [])
    assert brand["is_name"] and brand["level"] == 0 and brand["gloss"] == "(name)"
    # Erhua/see refs resolve in-place (preserving gloss count & numbering); CL: hidden in describe()
    kd = dic.candidates("快点儿")[0][1]
    assert kd and not any("erhua variant" in g for g in kd)
    assert "CL:" not in dic.describe("苹果") and "[" not in dic.describe("苹果")
    # 带: CL: stays at index 9 so gloss 11 stays 'to carry' / 12 stays 'to take along'
    dai_gl = dic.candidates("带")[0][1]
    assert dai_gl[8].startswith("CL:") and "take along" in dai_gl[11]
    assert "9 " not in dic.describe("带") and "12 to take along" in dic.describe("带")


def test_filter_cue_names_and_erhua(dic):
    out = dic.filter_cue({"start": 0, "end": 1, "hanzi": "我去过北京。", "pinyin_ocr": ""})
    bj = next(w for w in out["words"] if w["word"] == "北京")
    assert bj["is_name"] and bj["level"] > 0 and not out["has_name"]
    out = dic.filter_cue({"start": 0, "end": 1, "hanzi": "天呐，好多点儿。", "pinyin_ocr": ""})
    assert out["level"] < 99


# ---------------------------------------------------------------- validation
def test_pick_problems_all_v2_checks(dic):
    w = src("我要走。")
    letter = lambda word, pron: D.LETTERS[[p for p, _ in dic.candidates(word)].index(pron)]
    ok = [
        {"w": "我", "entry": "A", "glosses": [1]},
        {"w": "要", "entry": letter("要", "yào"), "glosses": [1]},
        {"w": "走", "entry": "A", "glosses": [1]},
    ]
    assert F.pick_problems(w, _answer("我要走。", ok), dic) == []
    yao = [dict(ok[1], entry=letter("要", "yāo"))]
    assert "reads yào" in F.pick_problems(w, _answer("我要走。", [ok[0], *yao, ok[2]]), dic)[0]
    assert "no entry F" in F.pick_problems(w, _answer("我要走。", [dict(ok[0], entry="F"), *ok[1:]]), dic)[0]
    assert "glosses 1-" in F.pick_problems(w, _answer("我要走。", [dict(ok[0], glosses=[40]), *ok[1:]]), dic)[0]
    assert "no entry chosen" in F.pick_problems(w, _answer("我要走。", [dict(ok[0], entry=""), *ok[1:]]), dic)[0]
    assert "unchanged" in F.pick_problems(w, _answer("我想走。", ok), dic)[0]
    assert "pinyin must not be empty" in F.pick_problems(w, _answer("我要走。", ok, pinyin=""), dic)[0]
    assert "doesn't read the hanzi" in F.pick_problems(w, _answer("我要走。", ok, pinyin="wǒ zǒu。"), dic)[0]
    assert "'|'" in F.pick_problems(w, _answer("我要走。", ok, english="I | go."), dic)[0]
    w_de = src("我的。")
    de_ok = [{"w": "我", "entry": "A", "glosses": [1]}, {"w": "的", "entry": "A", "glosses": [1, 2, 3, 4]}]
    assert "1-2 senses" in F.pick_problems(w_de, _answer("我的。", de_ok, pinyin="wǒ de。"), dic)[0]
    # Fix #1: '|' in source cue still caught even if model stripped it without splitting
    w_pipe = src("你喜欢吗？|喜欢。")
    pipe_ok = [{"w": "你", "entry": "A", "glosses": [1]}, {"w": "喜欢", "entry": "A", "glosses": [1]},
               {"w": "吗", "entry": "A", "glosses": [1]}, {"w": "喜欢", "entry": "A", "glosses": [1]}]
    assert "'|'" in F.pick_problems(w_pipe, _answer("你喜欢吗？喜欢。", pipe_ok,
                                                    pinyin="nǐ xǐhuan ma？ xǐhuan。"), dic)[0]
    # Fix #2: single_card=True rejects multi-card recheck answer
    two = {"cards": [_answer("我要", ok[:2], pinyin="wǒ yào")["cards"][0],
                     _answer("走。", ok[2:], pinyin="zǒu。")["cards"][0]]}
    assert "exactly 1 card" in F.pick_problems(w, two, dic, single_card=True)[0]
    # Fix #5: internal split leaving <4 CJK chars is re-asked
    w_short = src("我觉得还可以，对。")
    short_split = {"cards": [_answer("我觉得还可以，", [], pinyin="wǒ juéde hái kěyǐ，")["cards"][0],
                             _answer("对。", [], pinyin="duì。")["cards"][0]]}
    assert any("fragment under 4" in p for p in F.pick_problems(w_short, short_split, dic))


def test_glued_words_and_unlisted_names(dic):
    assert set(dic.glued("几张")) >= {"几", "张"} and dic.glued("文件") == [] and dic.glued("张") == []
    w = src("要几张？")
    letter = lambda word, pron: D.LETTERS[[p for p, _ in dic.candidates(word)].index(pron)]
    yao = {"w": "要", "entry": letter("要", "yào"), "glosses": [1]}
    assert "split it" in F.pick_problems(
        w, _answer("要几张？", [yao, {"w": "几张", "entry": "", "glosses": []}], pinyin="yào jǐ zhāng？"), dic)[0]
    split = [yao, {"w": "几", "entry": letter("几", "jǐ"), "glosses": [1]}, {"w": "张", "entry": "A", "glosses": [1]}]
    assert F.pick_problems(w, _answer("要几张？", split, pinyin="yào jǐ zhāng？"), dic) == []
    assert dic.word("几张", "", [])["gloss"] == ""

    w_nm = src("吴亦凡说。")
    say = {"w": "说", "entry": letter("说", "shuō"), "glosses": [1]}
    if not dic.candidates("吴亦凡"):
        assert "NAME" in F.pick_problems(
            w_nm, _answer("吴亦凡说。", [{"w": "吴亦凡", "entry": "", "glosses": []}, say],
                          pinyin="Wú Yìfán shuō。"), dic)[0]
        assert F.pick_problems(
            w_nm, _answer("吴亦凡说。", [{"w": "吴亦凡", "entry": "NAME", "glosses": []}, say],
                          pinyin="Wú Yìfán shuō。"), dic) == []


# ---------------------------------------------------------------- finalize & audio guards
def test_card_checks_out_or_fails(dic):
    letter = lambda word, pron: D.LETTERS[[p for p, _ in dic.candidates(word)].index(pron)]
    words = [dic.word("我", "A", [1]), dic.word("要", letter("要", "yào"), [1]), dic.word("走", "A", [1])]
    card = {"hanzi": "我要走。", "pinyin": "wǒ yào zǒu。", "english": "I'm leaving.", "words": words, "flags": {}}
    assert F.Finalizer.problems(card) == []
    assert "not checked against the audio" in F.Finalizer.problems(dict(card, flags={"model": "?"}))[0]
    assert F.Finalizer.problems(dict(card, flags={"model": "?"}), fix={"fumbled": False}) == []
    assert "gave up" in F.Finalizer.problems(card, fix={"fumbled": True, "reason": "other speech"})[0]
    assert "kept changing" in F.Finalizer.problems(card, failed="the text model kept changing the text")[0]
    assert "'|'" in F.Finalizer.problems(dict(card, hanzi="对|我！"))[0]
    assert "fragment under 4" in F.Finalizer.problems(dict(card, short_split=True))[0]
    assert "audio change without a reason" in F.Finalizer.problems(dict(card, audio_bad_reason=True))[0]
    assert "readings differ" in F.Finalizer.problems(dict(card, pinyin="wǒ yāo zǒu。"))[0]
    assert "spell" in F.Finalizer.problems(dict(card, words=words[:2]))[0]
    assert "no English" in F.Finalizer.problems(dict(card, english=" "))[0]
    assert F.Finalizer.problems(dict(card, words=[*words[:2], dict(words[2], entry="", glosses=[])])) == []


def test_apply_audio_guards(dic):
    fin = F.Finalizer(dic)
    base = lambda: {"hanzi": "我要走。", "pinyin": "wǒ yào zǒu。", "english": "x",
                    "words": dic.default_words("我要走。"), "flags": {}, "flag_fields": [], "audio_ok": True}

    # Change with reason "ok" or "" is rejected
    c = base()
    fin.apply_audio(c, {"audio": "match", "hanzi": "我想走。", "pinyin": "", "fumbled": False, "reason": "ok"})
    assert c["hanzi"] == "我要走。" and c["audio_bad_reason"]

    # Fumbled card returns early and does NOT request Haiku recheck
    c = base()
    fin.apply_audio(c, {"audio": "mismatch", "hanzi": "我想走。", "pinyin": "", "fumbled": True, "reason": "other"})
    assert not c.get("needs_recheck") and not c["audio_ok"]

    # Bad audio fix (Gemini pinyin doesn't fit its corrected hanzi) fails instead of passing silently
    c = base()
    fin.apply_audio(c, {"audio": "match", "hanzi": "我想走。", "pinyin": "wǒ zǒu。",
                        "fumbled": False, "reason": "misheard"})
    assert c["audio_bad_fix"] and "doesn't fit" in F.Finalizer.problems(c)[0]

    # Valid hanzi fix with empty pinyin regenerates temporary pinyin and triggers Haiku recheck
    c = base()
    fin.apply_audio(c, {"audio": "match", "hanzi": "我想走。", "pinyin": "", "fumbled": False, "reason": "misheard"})
    assert c["hanzi"] == "我想走。" and P.pinyin_fits(c["hanzi"], c["pinyin"]) and c["needs_recheck"]


def test_mark_names_does_not_nest_spans():
    card = {"hanzi": "小猪佩奇和佩奇",
            "words": [{"word": "小猪佩奇", "is_name": True}, {"word": "佩奇", "is_name": True}]}
    assert BD.mark_names(card) == "<span class='name'>小猪佩奇</span>和<span class='name'>佩奇</span>"


def test_format_timestamp_and_source_footer():
    assert BD.format_timestamp(0.6) == "00:00:00"
    assert BD.format_timestamp("5.90") == "00:00:05"
    assert BD.format_timestamp("98.20") == "00:01:38"
    assert BD.format_timestamp("3602.60") == "01:00:02"

    card = {
        "start": 98.2,
        "sources": [["98.20", 0, 12], ["101.20", 0, 8]],
        "hanzi_orig": "原来<字>",
    }
    footer = BD.format_source("Mandarin Corner", "8EXHCbzYHq0", 'A & "B" Video', card)
    assert footer == (
        "Mandarin Corner · "
        "<a href='https://www.youtube.com/watch?v=8EXHCbzYHq0&amp;t=98s'>A &amp; &quot;B&quot; Video</a> · "
        "<a href='https://www.youtube.com/watch?v=8EXHCbzYHq0&amp;t=98s'>@00:01:38</a> "
        "<a href='https://www.youtube.com/watch?v=8EXHCbzYHq0&amp;t=101s'>@00:01:41</a>"
        "<br>Original: 原来&lt;字&gt;"
    )

    zero_card = {"start": 0.6, "sources": [["0.60", 0, 5]]}
    zero_footer = BD.format_source("Mandarin Corner", "abc12345678", "", zero_card)
    assert zero_footer == (
        "Mandarin Corner · "
        "<a href='https://www.youtube.com/watch?v=abc12345678'>abc12345678</a> · "
        "<a href='https://www.youtube.com/watch?v=abc12345678'>@00:00:00</a>"
    )

    titles = BD.load_titles("mc")
    assert titles["8EXHCbzYHq0"].startswith('The Rise of the Chinese "Passport Bros"?')


def test_claude_batch_keeps_unclaimed_results(tmp_path):
    import json
    from types import SimpleNamespace
    import llm

    state = tmp_path / "batch.json"
    batches = [{"id": "b1", "ids": {"r0": "vidA|1.00", "r1": "vidB|2.00"}}]
    msg = lambda d: SimpleNamespace(stop_reason="end_turn",
                                    content=[SimpleNamespace(type="text", text=json.dumps(d))],
                                    usage=SimpleNamespace(input_tokens=1, output_tokens=1,
                                                          cache_read_input_tokens=0,
                                                          cache_creation_input_tokens=0))
    rows = [SimpleNamespace(custom_id="r0", result=SimpleNamespace(type="succeeded", message=msg({"ok": 1}))),
            SimpleNamespace(custom_id="r1", result=SimpleNamespace(type="succeeded", message=msg({"ok": 2})))]
    cl = SimpleNamespace(messages=SimpleNamespace(batches=SimpleNamespace(
        retrieve=lambda bid: SimpleNamespace(id=bid, processing_status="ended", archived_at=None,
                                             results_url="https://example.invalid/r"),
        results=lambda bid: rows,
    )))
    saved = {}

    def save_subset(got):
        unclaimed = []
        for k, v in got.items():
            if k.startswith("vidA|"):
                saved[k] = v
            else:
                unclaimed.append(k)
        return unclaimed

    failed, kept = llm._collect_one(cl, batches, 0, save_subset, llm.Usage(), state)
    assert failed == 0 and kept is True and saved == {"vidA|1.00": {"ok": 1}}
    # vidB's unclaimed result stays in the state file for a later run
    remaining = json.loads(state.read_text())
    assert remaining == [{"id": "b1", "ids": {"r1": "vidB|2.00"}}]


def test_claude_batch_drops_expired_and_stale(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import llm

    # Results gone (archived): the batch is dropped instead of crashing every run
    state = tmp_path / "batch.json"
    batches = [{"id": "b1", "ids": {"r0": "vidA|1.00"}}]
    state.write_text(json.dumps(batches))
    cl = SimpleNamespace(messages=SimpleNamespace(batches=SimpleNamespace(
        retrieve=lambda bid: SimpleNamespace(id=bid, processing_status="ended", archived_at="2026-01-01",
                                             results_url=None),
        results=lambda bid: pytest.fail("must not fetch results of an archived batch"),
    )))
    assert llm._collect_one(cl, batches, 0, lambda got: None, llm.Usage(), state) == (0, False)
    assert batches == [] and not state.exists()

    # A pending result for an older prompt is not reused: its id is re-sent
    req = llm.Request("vidA|1.00", "sys", "new prompt", {"type": "object"})
    same = llm._request_hash("m", req, "low")
    state.write_text(json.dumps([{"id": "b1", "ids": {"r0": "vidA|1.00", "r1": "vidB|2.00"},
                                  "hashes": {"r0": "0" * 12, "r1": same}}]))
    created = []

    def create(requests):
        created.append([r["custom_id"] for r in requests])
        raise KeyboardInterrupt  # stop before polling

    monkeypatch.setattr(llm, "_claude_client", lambda: SimpleNamespace(
        messages=SimpleNamespace(batches=SimpleNamespace(create=create))))
    with pytest.raises(KeyboardInterrupt):
        llm.run_claude_batch([req], "m", lambda got: None, "low", llm.Usage(), state)
    assert len(created) == 1 and len(created[0]) == 1
    assert json.loads(state.read_text()) == [{"id": "b1", "ids": {"r1": "vidB|2.00"}, "hashes": {"r1": same}}]


def test_fatal_api_error_stops_immediately(monkeypatch):
    from types import SimpleNamespace
    import llm

    calls = 0

    def fake_post(*a, **kw):
        nonlocal calls
        calls += 1
        return SimpleNamespace(status_code=429, text='{"error": {"message": "generate_requests_per_model_per_day"}}')

    monkeypatch.setattr(llm.requests, "post", fake_post)
    with pytest.raises(llm.FatalAPIError, match="HTTP 429"):
        llm._post("https://example.invalid", {}, {})
    assert calls == 1

    reqs = [llm.Request(f"r{i}", "s", "u", {}) for i in range(5)]
    with pytest.raises(SystemExit):
        llm.run_parallel(reqs, lambda r: (_ for _ in ()).throw(llm.FatalAPIError("quota")),
                         lambda d: None, llm.Usage(), jobs=2, verbose=False)
