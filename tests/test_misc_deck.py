"""Offline unit tests for src/misc_deck.py and mixed deck extensions in src/decks.py."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import decks as DK  # noqa: E402
import dictionary as D  # noqa: E402
import misc_deck as M  # noqa: E402


@pytest.fixture(scope="module")
def dic():
    return D.Dictionary()


def _sample_entry(target="顺便", *, source="2026-12-26", note="Often placed before a verb."):
    return {
        "target": target,
        "target_entry": "A",
        "target_glosses": [1, 2],
        "note": note,
        "source": source,
        "examples": [
            {
                "hanzi": "你去超市的时候，顺便帮我买瓶牛奶吧。",
                "pinyin": "Nǐ qù chāoshì de shíhou，shùnbiàn bāng wǒ mǎi píng niúnǎi ba。",
                "english": "When you go to the supermarket, grab me a bottle of milk while you're at it.",
                "words": [
                    {"w": "你", "entry": "A", "glosses": [1]},
                    {"w": "去", "entry": "A", "glosses": [1]},
                    {"w": "超市", "entry": "A", "glosses": [1]},
                    {"w": "的", "entry": "A", "glosses": [2]},
                    {"w": "时候", "entry": "A", "glosses": [1]},
                    {"w": "顺便", "entry": "A", "glosses": [1]},
                    {"w": "帮", "entry": "A", "glosses": [1]},
                    {"w": "我", "entry": "A", "glosses": [1]},
                    {"w": "买", "entry": "A", "glosses": [1]},
                    {"w": "瓶", "entry": "A", "glosses": [1]},
                    {"w": "牛奶", "entry": "A", "glosses": [1]},
                    {"w": "吧", "entry": "B", "glosses": [1]},
                ],
                "grammar": "",
            },
            {
                "hanzi": "我下班以后顺便去取了快递。",
                "pinyin": "Wǒ xiàbān yǐhòu shùnbiàn qù qǔ le kuàidì。",
                "english": "After getting off work, I picked up my package on the way.",
                "words": [
                    {"w": "我", "entry": "A", "glosses": [1]},
                    {"w": "下班", "entry": "A", "glosses": [1]},
                    {"w": "以后", "entry": "A", "glosses": [1]},
                    {"w": "顺便", "entry": "A", "glosses": [1]},
                    {"w": "去", "entry": "A", "glosses": [1]},
                    {"w": "取", "entry": "A", "glosses": [1]},
                    {"w": "了", "entry": "A", "glosses": [1]},
                    {"w": "快递", "entry": "A", "glosses": [1]},
                ],
                "grammar": "",
            },
        ],
    }


def test_lookup_and_inspect(dic):
    existing = [{"target": "顺便", "target_gloss": "conveniently", "source": "2026-12-20"}]
    res = M.lookup_words(["顺便", "说不上来"], dic, existing)
    assert len(res) == 2
    assert res[0]["exists"] is True and res[0]["existing_source"] == "2026-12-20"
    assert res[0]["in_dict"] is True and res[0]["hsk_level"] == 7
    assert res[1]["exists"] is False

    insp = M.inspect_sentences(["你去超市的时候，顺便帮我买瓶牛奶吧。"], dic)
    assert len(insp["sentences"]) == 1
    assert insp["sentences"][0]["prefetch_pinyin"]
    assert "顺便" in insp["dictionary"]
    assert "把" in insp["known_grammar"]


def test_validate_cedict_and_ai_gloss(dic):
    errs, card = M.validate_entry(_sample_entry(), dic, added_at="2026-12-26")
    assert errs == [] and card is not None
    assert card["target"] == "顺便"
    assert card["target_pinyin"] == "shùnbiàn"
    assert card["ai_gloss"] is False
    assert "lesson::2026-12-26" in card["tags"]
    assert len(card["examples"]) == 2
    assert card["examples"][0]["words"][0]["exact_level"] == 1

    # Non-CEDICT phrase with AI-written gloss and split breakdown words
    ai_entry = {
        "target": "吃得太饱",
        "target_pinyin": "chī de tài bǎo",
        "target_entry": "",
        "target_gloss": "to eat too much; overly full",
        "ai_gloss": True,
        "examples": [
            {
                "hanzi": "今天晚饭吃得太饱了。",
                "pinyin": "Jīntiān wǎnfàn chī de tài bǎo le。",
                "english": "I ate way too much for dinner today.",
                "words": [
                    {"w": "今天", "entry": "A", "glosses": [1]},
                    {"w": "晚饭", "entry": "A", "glosses": [1]},
                    {"w": "吃", "entry": "A", "glosses": [1]},
                    {"w": "得", "entry": "C", "glosses": [1]},
                    {"w": "太", "entry": "A", "glosses": [2]},
                    {"w": "饱", "entry": "A", "glosses": [1]},
                    {"w": "了", "entry": "A", "glosses": [1]},
                ],
                "grammar": "",
            },
        ],
    }
    errs2, card2 = M.validate_entry(ai_entry, dic, default_source="2026-12-26", added_at="2026-12-26")
    assert errs2 == [] and card2 is not None
    assert card2["ai_gloss"] is True and "gloss::ai" in card2["tags"]
    assert card2["target_level"] == D.UNKNOWN


def test_validate_catches_errors(dic):
    # Target missing from example
    bad = _sample_entry()
    bad["examples"][0]["hanzi"] = "你去超市的时候帮我买瓶牛奶吧。"
    errs, card = M.validate_entry(bad, dic)
    assert card is None and any("must contain target word" in e for e in errs)

    # Reading mismatch between target_pinyin and target_entry (行 A=háng vs xíng)
    bad_py = _sample_entry(target="行")
    bad_py["target_entry"] = "A"
    bad_py["target_glosses"] = [1]
    bad_py["target_pinyin"] = "xíng" if dic.candidates("行")[0][0].startswith("h") else "háng"
    bad_py["examples"] = [{
        "hanzi": "这样行吗？",
        "pinyin": "Zhèyàng xíng ma？",
        "english": "Is this okay?",
        "words": [
            {"w": "这样", "entry": "A", "glosses": [1]},
            {"w": "行", "entry": "C", "glosses": [7]},
            {"w": "吗", "entry": "B", "glosses": [1]},
        ],
    }]
    errs2, card2 = M.validate_entry(bad_py, dic)
    assert card2 is None and any("disagrees with entry" in e for e in errs2)


def test_merge_deck_formatting_and_cli(tmp_path, dic):
    errs, c1 = M.validate_entry(_sample_entry(source="2026-12-26"), dic, added_at="2026-12-26")
    assert errs == []

    # Format check: word-note and custom source rendered in VOCAB_READ_MODEL fields
    fields = DK.format_word_fields(c1, "Misc")
    assert "<div class='word-note'>Often placed before a verb.</div>" in fields[1]
    assert "Misc · 2026-12-26 · 2 examples" == fields[5]
    assert ".word-note" in DK.VOCAB_CSS and ".nightMode .word-note" in DK.VOCAB_CSS

    # Merge: add, skip duplicate by default, update when requested
    merged, added, updated, skipped = M.merge_cards([], [c1])
    assert added == ["顺便"] and updated == [] and skipped == []
    merged2, added2, updated2, skipped2 = M.merge_cards(merged, [c1])
    assert added2 == [] and updated2 == [] and len(skipped2) == 1
    errs_u, c1_upd = M.validate_entry(_sample_entry(source="2026-12-27", note="Updated note"), dic, added_at="2026-12-27")
    assert errs_u == []
    merged3, added3, updated3, skipped3 = M.merge_cards(merged, [c1_upd], update_words=["顺便"])
    assert updated3 == ["顺便"] and merged3[0]["id"] == merged[0]["id"] and merged3[0]["note"] == "Updated note"

    # End-to-end CLI: dry-run, add, duplicate skip, build, list
    batch_path = tmp_path / "batch.json"
    cards_path = tmp_path / "cards.json"
    apkg_path = tmp_path / "misc.apkg"
    batch_path.write_text(json.dumps({"source": "2026-12-26", "entries": [_sample_entry()]}, ensure_ascii=False), encoding="utf-8")

    py = sys.executable
    script = str(ROOT / "src" / "misc_deck.py")

    r_dry = subprocess.run([py, script, "add", str(batch_path), "--dry-run", "--cards", str(cards_path), "--out", str(apkg_path)],
                           capture_output=True, text=True, check=True)
    assert "[DRY RUN]" in r_dry.stdout and not cards_path.exists() and not apkg_path.exists()

    r_add = subprocess.run([py, script, "add", str(batch_path), "--cards", str(cards_path), "--out", str(apkg_path)],
                           capture_output=True, text=True, check=True)
    assert "[SAVED]" in r_add.stdout and cards_path.exists() and apkg_path.exists() and apkg_path.stat().st_size > 0

    r_dup = subprocess.run([py, script, "add", str(batch_path), "--cards", str(cards_path), "--out", str(apkg_path)],
                           capture_output=True, text=True, check=True)
    assert "skipped=1" in r_dup.stdout

    r_list = subprocess.run([py, script, "list", "--cards", str(cards_path)], capture_output=True, text=True, check=True)
    assert "顺便" in r_list.stdout


def test_sentence_and_comparison_cards_and_mixed_apkg(tmp_path, dic):
    import sqlite3
    import zipfile

    sent_entry = {
        "kind": "sentence",
        "hanzi": "今天天气真好，我们去公园吧。",
        "pinyin": "Jīntiān tiānqì zhēn hǎo，wǒmen qù gōngyuán ba。",
        "english": "The weather is really nice today, let's go to the park.",
        "note": "Casual spoken invitation.",
        "words": [
            {"w": "今天", "entry": "A", "glosses": [1]},
            {"w": "天气", "entry": "A", "glosses": [1]},
            {"w": "真", "entry": "A", "glosses": [1]},
            {"w": "好", "entry": "A", "glosses": [1]},
            {"w": "我们", "entry": "A", "glosses": [1]},
            {"w": "去", "entry": "A", "glosses": [1]},
            {"w": "公园", "entry": "A", "glosses": [1]},
            {"w": "吧", "entry": "B", "glosses": [1]},
        ],
        "grammar": "",
        "source": "social-media",
    }
    errs_s, s_card = M.validate_entry(sent_entry, dic, added_at="2026-12-30")
    assert errs_s == [] and s_card is not None
    assert s_card["kind"] == "sentence"
    assert "source::social-media" in s_card["tags"]

    cmp_entry = {
        "kind": "comparison",
        "note": "贝 (money) vs 提手旁 扌 (hand/impact)",
        "source": "2026-12-30",
        "items": [
            {"text": "赚", "entry": "A", "glosses": [1], "gloss": "earn; make money", "cue": "贝 money", "anchors": ["赚钱"]},
            {"text": "撞", "entry": "A", "glosses": [1], "gloss": "crash into; bump", "cue": "扌 hand", "anchors": ["撞车"]},
        ],
        "examples": [
            {
                "target": "赚",
                "hanzi": "他今年赚了很多钱。",
                "pinyin": "Tā jīnnián zhuàn le hěn duō qián。",
                "english": "He made a lot of money this year.",
                "words": [
                    {"w": "他", "entry": "A", "glosses": [1]},
                    {"w": "今年", "entry": "A", "glosses": [1]},
                    {"w": "赚", "entry": "A", "glosses": [1]},
                    {"w": "了", "entry": "A", "glosses": [1]},
                    {"w": "很", "entry": "A", "glosses": [1]},
                    {"w": "多", "entry": "A", "glosses": [1]},
                    {"w": "钱", "entry": "A", "glosses": [1]},
                ],
                "grammar": "",
            }
        ],
    }
    errs_c, c_card = M.validate_entry(cmp_entry, dic, added_at="2026-12-30")
    assert errs_c == [] and c_card is not None
    assert c_card["kind"] == "comparison" and len(c_card["items"]) == 2
    assert c_card["items"][0]["pinyin"] == "zhuàn"
    assert c_card["items"][1]["pinyin"] == "zhuàng"

    # Comparison formatting check
    cmp_fields = DK.format_comparison_fields(c_card, "Misc")
    assert "cmp-chip" in cmp_fields[0] and "赚" in cmp_fields[0] and "撞" in cmp_fields[0]
    assert "compare-note" in cmp_fields[1]
    assert "赚钱" in cmp_fields[2] and "扌 hand" in cmp_fields[2]
    assert "<span class='hl'>赚</span>" in cmp_fields[3]
    assert cmp_fields[4] == "Misc · 2026-12-30 · 2 items"

    # Reversed comparison items deduplicate as the same card
    cmp_rev = {**cmp_entry, "items": list(reversed(cmp_entry["items"]))}
    errs_cr, c_card_rev = M.validate_entry(cmp_rev, dic, added_at="2026-12-30")
    assert errs_cr == []
    errs_v, v_card = M.validate_entry(_sample_entry(), dic, added_at="2026-12-30")
    assert errs_v == []

    merged, added, updated, skipped = M.merge_cards([], [v_card, s_card, c_card, c_card_rev])
    assert len(added) == 3 and len(skipped) == 1 and skipped[0][1] == "duplicate within batch"

    # Lookup reports comparison membership
    lu = M.lookup_words(["赚"], dic, merged)
    assert lu[0]["in_comparisons"] == ["赚·撞"]

    # Build mixed .apkg and verify all 3 note types live in one single "Misc" deck
    apkg = tmp_path / "misc.apkg"
    M.build_misc_deck(merged, out_path=apkg)
    assert apkg.exists() and apkg.stat().st_size > 0
    with zipfile.ZipFile(apkg) as zf:
        db_bytes = zf.read("collection.anki2")
    db_path = tmp_path / "col.sqlite"
    db_path.write_bytes(db_bytes)
    con = sqlite3.connect(db_path)
    decks = json.loads(con.execute("SELECT decks FROM col").fetchone()[0])
    models = json.loads(con.execute("SELECT models FROM col").fetchone()[0])
    notes = con.execute("SELECT guid, mid FROM notes").fetchall()
    con.close()

    deck_names = {d["name"] for d in decks.values() if d["name"] != "Default"}
    assert deck_names == {"Misc"}
    assert len(notes) == 3
    model_names = {models[str(mid)]["name"] for _, mid in notes}
    assert model_names == {"Drama Vocab Reading (Multi-Example)", "Ebook Reading", "Vocab Comparison"}
    # Existing vocab card keeps stable tutoring GUID
    expected_vocab_guid = DK.guid_for("vocab_multi_read", "tutoring", "顺便")
    assert any(g == expected_vocab_guid for g, _ in notes)


def test_comparison_validation_errors(dic):
    errs, card = M.validate_entry({"kind": "comparison", "items": [{"text": "赚", "entry": "A", "glosses": [1]}]}, dic)
    assert card is None and any("at least 2 items" in e for e in errs)

    bad_ex = {
        "kind": "comparison",
        "items": [
            {"text": "叶", "entry": "A", "glosses": [1], "gloss": "leaf"},
            {"text": "吓", "entry": "A", "glosses": [1], "gloss": "scare"},
        ],
        "examples": [{
            "hanzi": "今天天气真好。",
            "pinyin": "Jīntiān tiānqì zhēn hǎo。",
            "english": "Nice weather today.",
            "words": [
                {"w": "今天", "entry": "A", "glosses": [1]},
                {"w": "天气", "entry": "A", "glosses": [1]},
                {"w": "真", "entry": "A", "glosses": [1]},
                {"w": "好", "entry": "A", "glosses": [1]},
            ],
        }],
    }
    errs2, card2 = M.validate_entry(bad_ex, dic)
    assert card2 is None and any("must contain one of" in e for e in errs2)
