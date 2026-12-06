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
    body = "<p>第一章</p><p>" + "我走进村子的时候天色已经很晚了。" * 35 + "</p>"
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
    assert title == "测试书" and len(chs) == 1 and chs[0]["title"] == "第一章"


def test_window_problems_and_build_decks(tmp_path, dic):
    w = [{"id": "ch01_0001", "chapter_index": 1, "chapter": "第一章",
          "hanzi": "福贵走了。", "level": 1, "words": dic.default_words("福贵走了。")}]
    ok = {"cards": [{"i": 1, "pinyin": "Fúguì zǒu le。", "english": "Fugui left.",
                     "words": [{"w": "福贵", "entry": "NAME", "glosses": []},
                               {"w": "走", "entry": "A", "glosses": [1]},
                               {"w": "了", "entry": "A", "glosses": [1]}],
                     "needs_grammar": False, "grammar_focus": ""}]}
    assert E.window_problems(w, ok, dic) == []
    # Wrong count or bad pinyin caught
    assert "exactly 1" in E.window_problems(w, {"cards": []}, dic)[0]
    bad_py = {"cards": [dict(ok["cards"][0], pinyin="Fúguì le。")]}
    assert "doesn't read" in E.window_problems(w, bad_py, dic)[0]

    # End-to-end finalize + dual deck build (chapters + HSK)
    bdir = tmp_path / "book"
    (bdir / "passes").mkdir(parents=True)
    E.write_json(bdir / "passes" / "cleanup.json",
                 {"ch01_0001": {"keys": ["ch01_0001"], "version": 1, "attempt": 1, "raw": ok}})
    cards = E.finalize_book(bdir, w, dic)
    assert len(cards) == 1 and cards[0]["fail"] is None
    ch_pkg, hsk_pkg = E.build_ebook_decks(cards, "huozhe_test", "活着", out_dir=tmp_path)
    assert ch_pkg.exists() and hsk_pkg.exists()
