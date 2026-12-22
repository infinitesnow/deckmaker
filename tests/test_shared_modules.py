"""Unit tests for the unified shared modules (paths, media, decks, annotate, grammar, formats)."""
import ast
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import annotate as A  # noqa: E402
import decks as DK  # noqa: E402
import dictionary as D  # noqa: E402
import grammar as G  # noqa: E402
import llm  # noqa: E402
import media as M  # noqa: E402
import paths  # noqa: E402
from formats.hardsub_cjk import HardsubCjkFormat  # noqa: E402


@pytest.fixture(scope="module")
def dic():
    return D.Dictionary()


def test_paths_cjk_and_video_list():
    assert paths.cjk("你好, world! 123。") == "你好"
    items = paths.load_video_list("mc")
    assert len(items) > 10
    by_id = dict(items)
    assert by_id["8EXHCbzYHq0"].startswith('The Rise of the Chinese "Passport Bros"?')


def test_dictionary_caching_and_split_compound(dic):
    assert D.load_hsk() is D.load_hsk()
    assert D.load_cedict() is D.load_cedict()
    assert D.exact_hsk_level("翻译") == 4
    assert D.exact_hsk_level("支流") == D.UNKNOWN
    assert dic.is_dict_word("事务") and not dic.is_dict_word("事务部")
    assert dic.split_compound("事务部") == ["事务", "部"]
    assert dic.split_compound("那一天", keep_unmatched=True) == ["那", "一", "天"]


def test_decks_formatters_and_builders(tmp_path):
    assert DK.format_timestamp(98.2) == "00:01:38"
    assert DK.format_timestamp(98.2, compact=True) == "1:38"
    assert DK.format_timestamp(3661, compact=True) == "1:01:01"
    assert DK.slow_deck_path(Path("/tmp/mc.apkg")) == Path("/tmp/mc_0.5x.apkg")
    assert DK.format_hsk_badge(7) == "HSK7-9"
    assert DK.format_hsk_badge(D.UNKNOWN, unknown_label="Non-HSK") == "Non-HSK"

    card = {
        "hanzi": "沈念做翻译。",
        "pinyin": "Shěn Niàn zuò fānyì。",
        "english": "Shen Nian works as a translator.",
        "level": 4,
        "words": [
            {"word": "沈念", "pinyin": "Shěn Niàn", "level": 0, "gloss": "(name)", "is_name": True},
            {"word": "做", "pinyin": "zuò", "level": 1, "gloss": "do", "is_name": False},
            {"word": "翻译", "pinyin": "fānyì", "level": 4, "gloss": "translate", "is_name": False},
        ],
        "grammar": "line1\nline2",
    }
    html_full = DK.breakdown_table(card)
    assert "HSK4" in html_full and "<td class='lv'>name</td>" in html_full
    assert "<div class='grammar'>line1<br>line2</div>" in html_full

    html_target = DK.breakdown_table(card, target="翻译", include_grammar=False)
    assert "<tr class='target'><td>翻译</td>" in html_target
    assert "class='grammar'" not in html_target

    # Sentence card formatter + SentenceDeckBuilder (dedupe + HSK ordering)
    f_audio = DK.format_sentence_fields(card, "src", sound="[sound:a.mp3]", include_audio=True)
    assert len(f_audio) == 6 and f_audio[4] == "[sound:a.mp3]"
    f_no_audio = DK.format_sentence_fields(card, "src", include_audio=False)
    assert len(f_no_audio) == 5

    builder = DK.SentenceDeckBuilder(sort_by_level=True, dedupe=True)
    harder = dict(card, hanzi="复杂句子。", level=6)
    easier = dict(card, hanzi="简单句子。", level=2)
    clip_h = (tmp_path / "a.mka", 1.0, 2.0, tmp_path / "h.mp3")
    clip_dup = (tmp_path / "a.mka", 3.0, 4.0, tmp_path / "dup.mp3")
    assert builder.add_card("Test::Reading", harder, model=DK.EBOOK_MODEL, guid=DK.guid_for("h"),
                            source_line="s", tags=["level::HSK6"], clip=clip_h, include_audio=False) is True
    assert builder.add_card("Test::Reading", easier, model=DK.EBOOK_MODEL, guid=DK.guid_for("e"),
                            source_line="s", tags=["level::HSK2"], include_audio=False) is True
    # Duplicate CJK text skipped and its clip is NOT queued
    assert builder.add_card("Test::Reading", harder, model=DK.EBOOK_MODEL, guid=DK.guid_for("h2"),
                            source_line="s", tags=["level::HSK6"], clip=clip_dup, include_audio=False) is False
    assert len(builder.clips.clips) == 1
    # Clear clip queue before writing so we don't invoke ffmpeg on fake a.mka
    builder.clips.clips.clear()
    builder.clips.media.clear()
    out_sent = builder.write(tmp_path / "sent.apkg")
    assert out_sent.exists() and builder.count("Test::Reading") == 2
    assert builder.decks["Test::Reading"].notes[0].fields[0] == "简单句子。"

    # Word card formatter + audio-less build_word_package (e.g. ebook vocab)
    word_card = {
        "rank": 1, "target": "翻译", "count": 12,
        "target_pinyin": "fānyì", "target_gloss": "translate", "target_level": 4,
        "examples": [card], "skip": None, "fail": None,
    }
    wfields = DK.format_word_fields(word_card, "Book Title")
    assert wfields[0] == "翻译" and "<span class='hl'>翻译</span>" in wfields[2]
    assert "<summary>Breakdown</summary>" in wfields[3]
    out_word = DK.build_word_package([word_card], slug="book_vocab", title="Book Vocab",
                                     out_path=tmp_path / "word.apkg")
    assert out_word.exists() and out_word.stat().st_size > 0

    built = []
    DK.build_with_slow(lambda p, sp: built.append((p.name, sp)), tmp_path / "deck.apkg", include_slow=True)
    assert built == [("deck.apkg", 1.0), ("deck_0.5x.apkg", 0.5)]


def test_media_url_and_parse_video_id():
    assert M.youtube_url("abc12345678") == "https://www.youtube.com/watch?v=abc12345678"
    assert M.youtube_url("abc12345678", 0.4) == "https://www.youtube.com/watch?v=abc12345678"
    assert M.youtube_url("abc12345678", 98.9) == "https://www.youtube.com/watch?v=abc12345678&t=98s"
    assert M.parse_video_id("https://youtu.be/abc12345678") == "abc12345678"


def test_annotate_run_windows_and_reask(tmp_path, monkeypatch, dic):
    src = {
        "id": "s1",
        "hanzi": "我要走。",
        "pinyin": "Wǒ yào zǒu。",
        "level": 1,
        "words": dic.default_words("我要走。"),
    }
    wins = [[src]]
    cpath = tmp_path / "annotate.json"
    saved = {}
    calls = []

    def fake_run(reqs, backend, save, **kw):
        calls.append([r.id for r in reqs])
        if len(calls) == 1:
            # Attempt 1: missing english -> triggers attempt 2 re-ask
            save({"s1": {"cards": [{
                "i": 1, "fixed_pinyin": "", "english": "",
                "words": [
                    {"w": "我", "entry": "A", "glosses": [1]},
                    {"w": "要", "entry": "B", "glosses": [1]},
                    {"w": "走", "entry": "A", "glosses": [1]},
                ],
                "needs_grammar": False, "grammar_focus": "",
            }]}})
        else:
            save({"s1": {"cards": [{
                "i": 1, "fixed_pinyin": "", "english": "I want to leave.",
                "words": [
                    {"w": "我", "entry": "A", "glosses": [1]},
                    {"w": "要", "entry": "B", "glosses": [1]},
                    {"w": "走", "entry": "A", "glosses": [1]},
                ],
                "needs_grammar": False, "grammar_focus": "",
            }]}})

    monkeypatch.setattr(llm, "run", fake_run)
    A.run_annotate_windows(
        wins, lambda w: "prompt", "sys", cpath, saved, dic,
        version=1, backend="claude:test", jobs=1,
        state=tmp_path / "s1.json", reask_state=tmp_path / "s2.json",
    )
    assert calls == [["s1"], ["s1"]]
    # Stored per sentence ID (no window wrapper), attempt 2 overwrote attempt 1
    assert saved["s1"]["attempt"] == 2
    card = A.resolve_annotated_card(src, saved["s1"]["raw"], dic, allow_blank=True)
    assert card["fail"] is None and card["english"] == "I want to leave."

    # Empty words list on an annotated card must fail instead of silently falling back
    bad_empty = A.resolve_annotated_card(src, {"fixed_pinyin": "", "english": "I want to leave.", "words": []}, dic)
    assert bad_empty["fail"] and "missing words" in bad_empty["fail"]

    # Legacy window-keyed entries and version filtering work via index_annotations
    legacy = {"s1": {"keys": ["s1"], "version": 1, "attempt": 1, "raw": {"cards": [{"english": "old"}]}}}
    assert "s1" in A.index_annotations(legacy, version=1)
    assert "s1" not in A.index_annotations(legacy, version=2)


def test_review_bugfix_regressions(tmp_path, monkeypatch, dic):
    import ebook as E
    import finalize as F
    import vocab_deck as V

    # 1. llm.run_with_reask does not trigger attempt 2 for sync backend even if state2 exists
    state2 = tmp_path / "reask.json"
    state2.write_text("[]", encoding="utf-8")
    seen_calls = []
    monkeypatch.setattr(llm, "run", lambda reqs, backend, save, **kw: seen_calls.append(len(reqs)))
    llm.run_with_reask([], lambda: [], lambda r, a: None, "claude:test", state2=state2)
    assert seen_calls == [0]  # only attempt 1; no spurious attempt 2

    # 2. Finalizer flags empty words on an annotated card
    vdir = tmp_path / "mc" / "emptywords1"
    (vdir / "passes").mkdir(parents=True)
    paths.write_json(vdir / "cues.json", [{"start": 1.0, "end": 2.5, "hanzi": "我要走。", "pinyin_ocr": "", "english": "I go.", "conf": 0.99}])
    paths.write_json(vdir / "passes" / "cleanup.json", {
        "1.00": {"keys": ["1.00"], "version": 4, "attempt": 1, "raw": {"cards": [{
            "hanzi": "我要走。", "pinyin": "Wǒ yào zǒu。", "english": "I want to go.",
            "words": [], "needs_grammar": False, "grammar_focus": "", "flag": "", "flag_fields": [],
        }]}}
    })
    cards = F.Finalizer(dic).video(vdir)
    assert "model" in cards[0]["flags"] and "missing words" in cards[0]["flags"]["model"]

    # 3. vocab_deck.pick_prompt keeps exact double-space separator & merge_vtt_cues preserves OCR conf
    occ = {"center": 0, "indices": [0], "cues": [{"start": 1.0, "end": 2.5, "hanzi": "法语翻译"}]}
    assert "  [0] 1.0-2.5s  法语翻译 *" in V.pick_prompt("翻译", 5, [occ], {})
    merged = V.merge_vtt_cues([{"start": 1.0, "end": 2.0, "hanzi": "你好", "conf": 0.82}])
    assert merged[0]["conf"] == 0.82

    # 4. ebook source_line HTML-escapes special characters in book_title / chapter
    ecard = {
        "id": "ch01_0001", "chapter_index": 1, "chapter": "A & <B>",
        "hanzi": "我要走。", "pinyin": "Wǒ yào zǒu。", "english": "I leave.",
        "words": dic.default_words("我要走。"), "level": 1, "skip": None, "fail": None,
    }
    ch_path, _ = E.build_ebook_decks([ecard], "esc_test", "Book <1> & 2", out_dir=tmp_path)
    assert ch_path.exists()

    # 5. collect_grammar_entries respects same_group (ebook chapters) and use_context=False
    gpath = tmp_path / "g.json"
    c1 = {"id": "1", "chapter_index": 1, "hanzi": "甲。", "needs_grammar": True, "grammar_focus": "f1", "skip": None, "fail": None}
    c2 = {"id": "2", "chapter_index": 2, "hanzi": "乙。", "needs_grammar": True, "grammar_focus": "f2", "skip": None, "fail": None}
    entries = G.collect_grammar_entries([c1, c2], gpath, same_group=lambda a, b: a["chapter_index"] == b["chapter_index"])
    assert entries[1][4] == "" and entries[1][6] == ""  # no bleed across chapters
    entries_nc = G.collect_grammar_entries([c1, c2], gpath, use_context=False)
    assert entries_nc[0][4] == "" and entries_nc[0][5] == ""


def test_grammar_run_pass_saves_and_tracks_unclaimed(tmp_path, monkeypatch):
    gpath = tmp_path / "grammar.json"
    card = {
        "hanzi": "比这个八十块钱便宜点，这个票价八十。",
        "pinyin": "Bǐ zhège bāshí kuài qián piányi diǎn, zhège piàojià bāshí。",
        "english": "It's a bit cheaper than the 80-yuan option; this ticket price is 80.",
        "words": [{"word": "便宜", "pinyin": "piányi", "gloss": "cheap"}],
        "grammar_focus": "比",
    }
    captured = {}

    def fake_run(reqs, backend, save, **kw):
        captured["user"] = reqs[0].user
        captured["system"] = reqs[0].system
        captured["unclaimed"] = save({"c1": {"note": "Core: [那个]比这个八十块钱[的]便宜点"}, "other": {"note": "ignored"}})

    monkeypatch.setattr(llm, "run", fake_run)
    G.run_grammar_pass([("c1", gpath, "c1", card, "", "", "")], "claude:test", state=tmp_path / "st.json")
    assert captured["unclaimed"] == ["other"]
    assert "In focus:" not in captured["user"]
    assert "Core: " in captured["system"] and "本来就" in captured["system"]
    assert paths.load_json(gpath) == {
        "c1": {"hanzi": card["hanzi"], "version": G.PROMPT_VERSION, "note": "Core: [那个]比这个八十块钱[的]便宜点"}
    }

    # collect_grammar_entries skips fresh v2 entries (including empty ""), re-queues legacy v1, and ignores grammar_focus
    paths.write_json(gpath, {
        "c1": {"hanzi": "甲。", "note": "old v1"},
        "c2": {"hanzi": "乙。", "version": G.PROMPT_VERSION, "note": ""},
        "c3": {"hanzi": "丙。", "version": G.PROMPT_VERSION, "note": "v2 note"},
    })
    cards = [
        {"id": "c1", "hanzi": "甲。", "needs_grammar": True, "grammar_focus": "legacy", "skip": None, "fail": None},
        {"id": "c2", "hanzi": "乙。", "needs_grammar": True, "grammar_focus": "ignored", "skip": None, "fail": None},
        {"id": "c3", "hanzi": "丙。", "needs_grammar": True, "grammar_focus": "ignored", "skip": None, "fail": None},
        {"id": "c4", "hanzi": "丁。", "needs_grammar": True, "grammar_focus": "ignored", "skip": None, "fail": None},
    ]
    entries = G.collect_grammar_entries(cards, gpath)
    assert [e[2] for e in entries] == ["c1", "c4"]
    assert entries[0][6] == ""        # no prev card
    assert entries[1][6] == "v2 note"  # fresh v2 note passed as prev_note


def test_llm_verbose_decision_request_does_not_crash(capsys):
    req = llm.DecisionRequest("d0", "input text", {"q1": {"type": "noul", "instructions": "test"}})
    saved = {}
    llm.run_parallel(
        [req],
        lambda r: ({"q1": {"noul": 0.9}}, {"prompt_tokens": 5}),
        lambda d: saved.update(d),
        llm.Usage(),
        jobs=1,
        verbose=True,
    )
    assert saved == {"d0": {"q1": {"noul": 0.9}}}
    assert "input text" in capsys.readouterr().out


def test_hardsub_cjk_format_region_and_accept():
    fmt = HardsubCjkFormat(crop_y=(0.60, 0.96), min_conf=0.65)
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    assert fmt.region(frame).shape == (36, 200, 3)
    assert fmt.accept("法语翻译", "", "", 0.80) is True
    assert fmt.accept("法语翻译", "", "", 0.50) is False
    assert fmt.accept("English only", "", "", 0.99) is False


def test_no_inverted_or_cross_frontend_imports():
    """Verify clean module layering: no imports from ebook in vocab_deck, and no
    imports from build_deck in lower pipeline stages or frontends."""
    def imported_modules(path):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module.split(".")[0])
        return mods

    assert "ebook" not in imported_modules(ROOT / "src" / "vocab_deck.py")
    for mod in ("asr.py", "finalize.py", "audio_check.py", "ebook.py", "vocab_deck.py"):
        assert "build_deck" not in imported_modules(ROOT / "src" / mod)
    # Only src/decks.py imports genanki directly
    genanki_importers = [
        p.relative_to(ROOT).as_posix()
        for p in sorted((ROOT / "src").rglob("*.py"))
        if "genanki" in imported_modules(p)
    ]
    assert genanki_importers == ["src/decks.py"]
