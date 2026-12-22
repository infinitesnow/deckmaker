"""Offline unit tests for src/ebook.py (EPUB splitting, normalization, validation, deck build)."""
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import dictionary as D  # noqa: E402
import ebook as E  # noqa: E402


@pytest.fixture(scope="module")
def dic():
    return D.Dictionary()


def test_normalize_text_preserves_shen_and_ning():
    assert E.normalize_text("後来他干什麽都很乾净。") == "后来他干什么都很干净。"
    assert E.normalize_text("沈先生宁静地看着牠。") == "沈先生宁静地看着它。"
    assert E.normalize_text("乾坤未定，藉着月光走，彷佛在做梦。") == "乾坤未定，借着月光走，仿佛在做梦。"
    assert E.normalize_text("就在这种 情况下，她像一个 lady。") == "就在这种情况下，她像一个 lady。"


def test_split_paragraph_quotes_and_long_clauses():
    # Closing quotes stay with their sentence
    p = "我说：“你去吧。”他点点头。"
    assert E.split_paragraph(p) == ["我说：“你去吧。”", "他点点头。"]

    # Very long literary sentence splits cleanly at internal comma near middle
    long_p = ("那一年的整个夏天，我如同一只乱飞的麻雀，游荡在知了和阳光充斥的村舍田野，"
              "我喜欢喝农民茶壶里的茶水，也喜欢听老人们讲过去的故事，每天从早走到晚都不觉得累。")
    parts = E.split_paragraph(long_p)
    assert len(parts) >= 2
    assert all(len(E.cjk(x)) <= E.MAX_SENT_CJK for x in parts)
    assert "".join(parts) == long_p


def test_parse_epub_skips_front_matter(tmp_path):
    epub = tmp_path / "mini.epub"
    body = ("<p>黄金时代</p><p>一</p><p>" + "我走进村子的时候天色已经很晚了。" * 20 + "</p>"
            "<p>二</p><p>" + "第二天早上太阳升起来了。" * 20 + "</p>")
    with zipfile.ZipFile(epub, "w") as z:
        z.writestr("META-INF/container.xml",
                   '<?xml version="1.0"?><container><rootfiles>'
                   '<rootfile full-path="OPS/content.opf"/></rootfiles></container>')
        z.writestr("OPS/content.opf",
                   '<?xml version="1.0"?><package><metadata><dc:title xmlns:dc="x">测试书</dc:title></metadata>'
                   '<manifest><item id="c0" href="cover.html"/><item id="c1" href="ch1.html"/></manifest>'
                   '<spine><itemref idref="c0"/><itemref idref="c1"/></spine></package>')
        z.writestr("OPS/cover.html", "<html><body><p>测试书</p><p>作者简介</p></body></html>")
        z.writestr("OPS/ch1.html", f"<html><body>{body}</body></html>")
    title, chs = E.parse_epub(epub)
    assert title == "测试书" and len(chs) == 1 and chs[0]["title"] == "黄金时代"
    _, secs = E.parse_epub(epub, select={1}, split_sections=True)
    assert [s["title"] for s in secs] == ["一", "二"]


def test_prefetch_pinyin_and_fixed_pinyin_flow(tmp_path, dic):
    py = E.prefetch_pinyin("我二十一岁时，正在云南插队。", dic)
    assert "Yúnnán" in py and E.pinyin_fits("我二十一岁时，正在云南插队。", py)
    assert "shíhou" in E.prefetch_pinyin("这个时候", dic)

    w = [{"id": "ch01_0001", "chapter_index": 1, "chapter": "第一章",
          "hanzi": "福贵走了。", "pinyin": E.prefetch_pinyin("福贵走了。", dic),
          "level": 1, "words": dic.default_words("福贵走了。")}]
    # Empty fixed_pinyin reuses prefetched pinyin
    ok_blank = {"cards": [{"i": 1, "fixed_pinyin": "", "english": "Fugui left.",
                           "words": [{"w": "福贵", "entry": "NAME", "glosses": []},
                                     {"w": "走", "entry": "A", "glosses": [1]},
                                     {"w": "了", "entry": "A", "glosses": [1]}],
                           "needs_grammar": False, "grammar_focus": ""}]}
    assert E.window_problems(w, ok_blank, dic) == []
    # Explicit fixed_pinyin overrides prefetched pinyin
    ok_fix = {"cards": [dict(ok_blank["cards"][0], fixed_pinyin="Fúguì zǒu le。")]}
    assert E.window_problems(w, ok_fix, dic) == []
    # Wrong count or bad fixed_pinyin caught
    assert "exactly 1" in E.window_problems(w, {"cards": []}, dic)[0]
    bad_py = {"cards": [dict(ok_blank["cards"][0], fixed_pinyin="Fúguì le。")]}
    assert "doesn't read" in E.window_problems(w, bad_py, dic)[0]

    # End-to-end finalize + dual deck build (chapters + HSK)
    bdir = tmp_path / "book"
    (bdir / "passes").mkdir(parents=True)
    E.write_json(bdir / "passes" / "cleanup.json",
                 {"ch01_0001": {"keys": ["ch01_0001"], "version": E.PROMPT_VERSION, "attempt": 1, "raw": ok_blank}})
    cards = E.finalize_book(bdir, w, dic)
    assert len(cards) == 1 and cards[0]["fail"] is None and cards[0]["pinyin"] == w[0]["pinyin"]
    ch_pkg, hsk_pkg = E.build_ebook_decks(cards, "huozhe_test", "活着", out_dir=tmp_path)
    assert ch_pkg.exists() and hsk_pkg.exists()

    # Legacy v1 cleanup.json with "pinyin" field still finalizes cleanly
    legacy = {"cards": [{"i": 1, "pinyin": "Fúguì zǒu le。", "english": "Fugui left.",
                         "words": ok_blank["cards"][0]["words"],
                         "needs_grammar": False, "grammar_focus": ""}]}
    E.write_json(bdir / "passes" / "cleanup.json",
                 {"ch01_0001": {"keys": ["ch01_0001"], "version": 1, "attempt": 1, "raw": legacy}})
    cards_v1 = E.finalize_book(bdir, w, dic)
    assert cards_v1[0]["fail"] is None and cards_v1[0]["pinyin"] == "Fúguì zǒu le。"

    # Decision overlay gates grammar note attachment in finalize_book (no stale/unflagged leak)
    E.write_json(bdir / "passes" / "cleanup.json",
                 {"ch01_0001": {"keys": ["ch01_0001"], "version": E.PROMPT_VERSION, "attempt": 1, "raw": ok_blank}})
    E.write_json(bdir / "passes" / "decision.json",
                 {"ch01_0001": {"version": 2, "hanzi": "福贵走了。", "needs_grammar": False, "is_junk": False}})
    E.write_json(bdir / "passes" / "grammar.json",
                 {"ch01_0001": {"hanzi": "福贵走了。", "version": 2, "note": "should not attach"}})
    assert "grammar" not in E.finalize_book(bdir, w, dic)[0]

    E.write_json(bdir / "passes" / "decision.json",
                 {"ch01_0001": {"version": 2, "hanzi": "福贵走了。", "needs_grammar": True, "is_junk": False}})
    assert E.finalize_book(bdir, w, dic)[0]["grammar"] == "should not attach"

    # Leftover glued non-dictionary word on attempt 2 is cleanly split in finalize_book
    w2 = [{"id": "ch01_0002", "chapter_index": 1, "chapter": "第一章",
           "hanzi": "那一天。", "pinyin": E.prefetch_pinyin("那一天。", dic),
           "level": 1, "words": dic.default_words("那一天。")}]
    glued_raw = {"cards": [{"i": 1, "fixed_pinyin": "", "english": "That day.",
                            "words": [{"w": "那", "entry": "A", "glosses": [1]},
                                      {"w": "一天", "entry": "", "glosses": []}],
                            "needs_grammar": False, "grammar_focus": ""}]}
    E.write_json(bdir / "passes" / "cleanup.json",
                 {"ch01_0002": {"keys": ["ch01_0002"], "version": E.PROMPT_VERSION, "attempt": 2, "raw": glued_raw}})
    cards_g = E.finalize_book(bdir, w2, dic)
    assert cards_g[0]["fail"] is None and [x["word"] for x in cards_g[0]["words"]] == ["那", "一", "天"]
