#!/usr/bin/env python3
"""Ebook (.epub) -> Reading-only Anki decks (both chapter-order and HSK-levelled).

Self-contained frontend reusing the shared dictionary, pinyin, validation,
grammar prompt, and LLM batch machinery without touching video pipelines.

Data layout:
  books/<slug>/
      chapters.json               parsed chapters & study-sized sentences
      passes/cleanup.json         Haiku 5.5 pinyin, English, CC-CEDICT, grammar flags
      passes/grammar.json         Sonnet 5.5 grammar notes
      cards.json                  finalized cards (pass checks or fail)
  out/decks/<slug>_chapters.apkg  Reading deck in narrative chapter order
  out/decks/<slug>_hsk.apkg       Reading deck grouped by HSK 3.0 level (HSK4 / HSK5+)

usage:
  ebook.py path/to/book.epub [--slug NAME] [--title TITLE]
           [--chapters 1-10] [--limit N] [--dry-run] [--no-grammar] [--build-only]
"""
import argparse
import hashlib
import html
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

import genanki
import jieba
from pypinyin import Style, pinyin as py

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm
from build_deck import CSS, breakdown_table, mark_names
from dictionary import Dictionary, LETTERS, dict_for, level_name, sentence_level
from finalize import _check_words, cjk
from grammar import SCHEMA as GRAMMAR_SCHEMA, SYSTEM as GRAMMAR_SYSTEM, prompt as grammar_prompt
from paths import CJK_RE, DECKS_DIR, ROOT, load_json, state_path, write_json
from pinyin import fullwidth, pinyin_fits, reading_mismatches, word_pinyin

BOOKS_DIR = ROOT / "books"
HAIKU_BACKEND = "claude-batch:claude-haiku-5-5"
SONNET_BACKEND = "claude-batch:claude-sonnet-5-5"
PROMPT_VERSION = 2
WINDOW_SIZE = 6
CONTEXT = 2
MAX_SENT_CJK = 48
MIN_SPLIT_CJK = 12

# Conservative traditional->simplified fixes for EPUBs converted from Traditional Chinese
# (leaves ambiguous characters like 沈/宁 untouched).
_TRAD_CHAR = str.maketrans("麽後牠夥於屍紮扞", "么后它伙于尸扎捍")
_CJK_OR_PUNCT = r"[\u4e00-\u9fff，。！？；：、“”‘’（）《》【】—…]"
_SECTION_RE = re.compile(r"^(?:[一二三四五六七八九十百零]+|第[一二三四五六七八九十百零\d]+[章节回部])$")
_OPEN_PUNCT = set("“‘「『（【《([")
_CLOSE_PUNCT = set("，。！？；：、…”’」』）】》—.,?!:;)]")
_FRONT_TITLES = {"封面", "版权", "版权信息", "目录", "作者简介", "内容简介", "出版说明", "序", "序言", "前言", "引子", "致谢", "后记"}

READ_FIELDS = [{"name": n} for n in ("Hanzi", "Pinyin", "English", "Breakdown", "Source")]
EBOOK_MODEL = genanki.Model(
    1607392411, "Ebook Reading", fields=READ_FIELDS, css=CSS,
    templates=[{"name": "Reading",
                "qfmt": "<div class='hanzi'>{{Hanzi}}</div>",
                "afmt": ("<div class='hanzi'>{{Hanzi}}</div><hr id=answer>"
                         "<div class='pinyin'>{{Pinyin}}</div>"
                         "<div class='english'>{{English}}</div>"
                         "{{Breakdown}}<div class='source'>{{Source}}</div>")}],
)

SYSTEM = """You turn sentences from a Chinese novel into clean Reading flashcards for an English-speaking learner.

You receive a window of consecutive numbered sentences (#1..#N) from a chapter, with a few surrounding sentences for narrative context. Return EXACTLY one entry per numbered sentence, in order (matching `i`), keeping each sentence's hanzi unchanged.

For each sentence:
- i: the sentence's number (1..N).
- fixed_pinyin: "" when the given prefetched `pinyin` is already accurate. Otherwise write the full corrected pinyin line — fix wrong polyphone readings (e.g. 地 dì->de, 得 dé->de, 长 cháng->zhǎng, 还 hái->huán, 行 xíng->háng, 着 zhe->zháo, 了 le->liǎo), spoken numbers (1. -> Yī.), wrong neutral tones, proper-name capitalization (e.g. 陈清扬 -> Chén Qīngyáng), or broken word splits; do NOT rewrite the line for trivial spacing differences. Must match every character of hanzi and agree with your chosen dictionary entries.
- english: a natural English translation of EXACTLY this sentence (use context to resolve pronouns and tone, but never include content from neighbouring sentences).
- words: the sentence's Chinese words in order, spelling its Chinese characters exactly. Keep the given split where convincing and re-segment where not: split glued non-dictionary phrases (几张 -> 几 + 张) and compounds whose dictionary sense doesn't fit here (有用 -> 有 + 用). Use entry "NAME" for characters, surnames, places, or brands (e.g. 福贵, 家珍, 王二, 陈清扬). Otherwise pick the CC-CEDICT entry letter matching this sentence's reading and meaning, and ONLY the 1-2 gloss numbers that fit this sentence. Use entry "" when the word isn't in the dictionary.
- needs_grammar: true when a learner at this sentence's level couldn't work out how the sentence means what the English says from the word glosses alone (constructions like 本来就, 把/被, result/potential complements, 是…的, 连…都, 越…越, 倒, 却, etc.). A plain 了 or question particle alone is not enough.
- grammar_focus: those constructions in a few words, else ""."""

SCHEMA = {
    "type": "object",
    "properties": {"cards": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "i": {"type": "integer"},
            "fixed_pinyin": {"type": "string"},
            "english": {"type": "string"},
            "words": {"type": "array", "items": {
                "type": "object",
                "properties": {
                    "w": {"type": "string"},
                    "entry": {"type": "string"},
                    "glosses": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["w", "entry", "glosses"],
                "additionalProperties": False,
            }},
            "needs_grammar": {"type": "boolean"},
            "grammar_focus": {"type": "string"},
        },
        "required": ["i", "fixed_pinyin", "english", "words", "needs_grammar", "grammar_focus"],
        "additionalProperties": False,
    }}},
    "required": ["cards"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------- EPUB extraction
class _HTMLExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.blocks, self.cur, self.skip = [], [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "title"):
            self.skip += 1
        elif tag in ("p", "div", "h1", "h2", "h3", "h4", "li", "br"):
            self._flush()

    def handle_endtag(self, tag):
        if tag in ("script", "style", "title"):
            self.skip = max(0, self.skip - 1)
        elif tag in ("p", "div", "h1", "h2", "h3", "h4", "li"):
            self._flush()

    def handle_data(self, data):
        if not self.skip:
            self.cur.append(data)

    def _flush(self):
        t = re.sub(r"\s+", " ", "".join(self.cur)).strip()
        if t:
            self.blocks.append(t)
        self.cur = []

    def blocks_out(self):
        self._flush()
        return self.blocks


def normalize_text(s):
    s = s.translate(_TRAD_CHAR)
    s = re.sub(r"乾(?!坤|隆)", "干", s)
    s = s.replace("藉着", "借着").replace("彷佛", "仿佛")
    s = re.sub(rf"(?<={_CJK_OR_PUNCT})\s+(?={_CJK_OR_PUNCT})", "", s)
    return s.strip()


def _cap_first(s):
    m = re.search(r"[A-Za-zāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜĀÁǍÀĒÉĚÈĪÍǏÌŌÓǑÒŪÚǓÙǕǗǙǛ]", s)
    if not m:
        return s
    i = m.start()
    return s[:i] + s[i].upper() + s[i + 1:]


def _token_pinyin(tok, dic):
    """Pinyin for one jieba CJK token: prefer unambiguous CC-CEDICT multi-char reading
    (preserves neutral tones and syllable apostrophes), else pypinyin."""
    if len(tok) >= 2:
        cands = dic.candidates(tok)
        if cands and len({c[0] for c in cands}) == 1:
            p = cands[0][0]
            ced = dic.cedict.get(tok, [])
            is_proper = bool(ced) and all(e[2] for e in ced) and not any("surname" in g for e in ced for g in e[1])
            return _cap_first(p) if is_proper else p
    parts = [s[0] for s in py(tok, style=Style.TONE)]
    return "".join(("'" + s if i and s[:1] in "aeoāáǎàēéěèōóǒò" else s) for i, s in enumerate(parts))


def prefetch_pinyin(hanzi, dic):
    """Generate baseline word-spaced pinyin via jieba + CC-CEDICT/pypinyin so the LLM
    only has to emit `fixed_pinyin` when a correction is actually needed."""
    out = []
    for tok in jieba.cut(hanzi):
        if not tok.strip():
            continue
        if CJK_RE.search(tok):
            p = _token_pinyin(tok, dic)
            out.append((" " if out and out[-1][-1] not in _OPEN_PUNCT else "") + p)
        else:
            for ch in tok:
                if ch in _CLOSE_PUNCT:
                    out.append(ch)
                elif ch in _OPEN_PUNCT:
                    out.append((" " if out and out[-1][-1] not in _OPEN_PUNCT else "") + ch)
                elif ch.strip():
                    need_sp = bool(out) and out[-1][-1] not in _OPEN_PUNCT and not out[-1][-1].isalnum()
                    out.append((" " if need_sp else "") + ch)
    return _cap_first(fullwidth("".join(out).strip()))


def _split_long_clause(sent):
    """Split an overlong sentence (> MAX_SENT_CJK) at internal '；' or '，'
    closest to the middle, never leaving fragments under MIN_SPLIT_CJK."""
    if len(cjk(sent)) <= MAX_SENT_CJK:
        return [sent]
    # Candidate cut positions right after '；' or '，' (outside quotes if possible)
    cuts = [m.end() for m in re.finditer(r"[；，][”」』）)]*", sent)]
    total = len(cjk(sent))
    best, best_dist = None, 10**9
    for pos in cuts:
        left_n = len(cjk(sent[:pos]))
        right_n = total - left_n
        if left_n >= MIN_SPLIT_CJK and right_n >= MIN_SPLIT_CJK:
            dist = abs(left_n - total / 2)
            if dist < best_dist:
                best, best_dist = pos, dist
    if best is None:
        return [sent]
    return _split_long_clause(sent[:best].strip()) + _split_long_clause(sent[best:].strip())


def split_paragraph(para):
    """Split a Chinese paragraph into study-sized sentences, keeping closing
    quotes/brackets attached to their sentence and splitting long sentences."""
    para = normalize_text(para)
    if not CJK_RE.search(para):
        return []
    # Split after terminal punctuation + any immediately following closing quotes/brackets
    raw = [s.strip() for s in re.split(r"(?<=[。！？…])(?=[”」』）)]*(?!$))", para)]
    # Re-attach stray leading closing quotes to previous sentence
    merged = []
    for part in raw:
        m = re.match(r"^([”」』）)]+)(.*)$", part)
        if m and merged:
            merged[-1] += m.group(1)
            part = m.group(2).strip()
        if part:
            merged.append(part)
    # Merge tiny trailing fragments (< 4 CJK, e.g. "嗯。", "好。") with neighbour if short
    out = []
    for s in merged:
        if out and len(cjk(s)) < 4 and len(cjk(out[-1])) + len(cjk(s)) <= MAX_SENT_CJK:
            out[-1] += s
        else:
            out.append(s)
    # Split any overlong sentences at internal commas/semicolons
    final = []
    for s in out:
        if CJK_RE.search(s):
            final.extend(_split_long_clause(s))
    return final


def _split_sections(title, body):
    """Split a chapter's body paragraphs on standalone section headings (一, 二, ..., 第一节)."""
    marks = [i for i, b in enumerate(body) if _SECTION_RE.match(b)]
    if len(marks) < 2:
        return [(title, body)]
    out = []
    if marks[0] > 0:
        out.append((title, body[:marks[0]]))
    for k, start in enumerate(marks):
        end = marks[k + 1] if k + 1 < len(marks) else len(body)
        sec_body = body[start + 1:end]
        if sec_body:
            out.append((body[start], sec_body))
    return out


def parse_epub(epub_path, include_front=False, select=None, split_sections=False):
    """Parse an EPUB into [{'index': int, 'title': str, 'sentences': [str]}]."""
    chapters, spine_idx = [], 0
    with zipfile.ZipFile(epub_path) as z:
        container = ET.fromstring(z.read("META-INF/container.xml"))
        opf_path = container.find(".//{*}rootfile").attrib["full-path"]
        opf_dir = Path(opf_path).parent
        opf = ET.fromstring(z.read(opf_path))
        manifest = {it.attrib["id"]: it.attrib["href"] for it in opf.findall(".//{*}manifest/{*}item")}
        spine = [it.attrib["idref"] for it in opf.findall(".//{*}spine/{*}itemref")]
        title_el = opf.find(".//{*}title")
        book_title = normalize_text(title_el.text) if title_el is not None and title_el.text else Path(epub_path).stem

        for idref in spine:
            href = (opf_dir / manifest[idref]).as_posix().lstrip("./")
            if href not in z.namelist():
                continue
            p = _HTMLExtractor()
            p.feed(z.read(href).decode("utf-8", errors="replace"))
            paras = [normalize_text(b) for b in p.blocks_out() if CJK_RE.search(b)]
            if not paras:
                continue
            cjk_total = sum(len(CJK_RE.findall(b)) for b in paras)
            heading = paras[0] if len(paras[0]) <= 30 and paras[0][-1] not in "。！？" else ""
            if not include_front and (cjk_total < 400 or heading in _FRONT_TITLES):
                continue
            body = paras[1:] if heading else paras
            spine_idx += 1
            if select is not None and spine_idx not in select:
                continue
            parts = _split_sections(heading or f"Chapter {spine_idx}", body) if split_sections else [
                (heading or f"Chapter {spine_idx}", body)
            ]
            for sec_title, sec_body in parts:
                sents = [s for para in sec_body for s in split_paragraph(para)]
                if sents:
                    chapters.append({
                        "index": len(chapters) + 1,
                        "title": sec_title,
                        "sentences": sents,
                    })
    return book_title, chapters


# ---------------------------------------------------------------- windows & validation
def build_items(chapters, dic):
    """-> flat list of learnable sentences with stable IDs and prefetched jieba pinyin."""
    items = []
    for ch in chapters:
        seq = 0
        for s in ch["sentences"]:
            info = dic.filter_cue({"start": 0.0, "end": 1.0, "hanzi": s, "pinyin_ocr": ""})
            if info["skip"]:
                continue
            seq += 1
            items.append({
                "id": f"ch{ch['index']:02d}_{seq:04d}",
                "chapter_index": ch["index"],
                "chapter": ch["title"],
                "hanzi": s,
                "pinyin": prefetch_pinyin(s, dic),
                "level": info["level"],
                "words": info["words"],
            })
    return items


def chunk_windows(items, size=WINDOW_SIZE):
    """Group items into windows of `size` without crossing chapter boundaries."""
    out, cur = [], []
    for it in items:
        if cur and (cur[-1]["chapter_index"] != it["chapter_index"] or len(cur) >= size):
            out.append(cur)
            cur = []
        cur.append(it)
    if cur:
        out.append(cur)
    return out


def prompt_words(w, dic):
    ws = [x["word"] for c in w for x in c["words"]]
    ws += [y for x in ws for y in dic.glued(x)]
    return list(dict.fromkeys(ws))


def window_prompt(all_items, w, dic, book_title):
    idx = all_items.index(w[0])
    ch = w[0]["chapter_index"]
    before = [c for c in all_items[max(0, idx - CONTEXT):idx] if c["chapter_index"] == ch]
    after = [c for c in all_items[idx + len(w):idx + len(w) + CONTEXT] if c["chapter_index"] == ch]
    lines = [f"Book: {book_title} — {w[0]['chapter']}", ""]
    if before:
        lines += ["Before:"] + [f"  {c['hanzi']}" for c in before] + [""]
    for n, c in enumerate(w, 1):
        lines += [
            f"#{n} {c['hanzi']}",
            f"   pinyin: {c.get('pinyin', '')}",
            f"   level: {level_name(c['level'])}   words: {' '.join(x['word'] for x in c['words'])}",
        ]
    if after:
        lines += ["", "After:"] + [f"  {c['hanzi']}" for c in after]
    lines += ["", "Dictionary:"] + [dic.describe(x) for x in prompt_words(w, dic)]
    return "\n".join(lines)


def reask_prompt(first_prompt, w, answer, problems, dic):
    shown = set(prompt_words(w, dic))
    ans = [x["w"] for g in answer.get("cards") or [] for x in g.get("words", []) if CJK_RE.search(x["w"])]
    new = [y for x in ans for y in ([x] if dic.candidates(x) else dic.glued(x)) if y not in shown]
    extra = (["", "Dictionary, words of your split:"] + [dic.describe(x) for x in dict.fromkeys(new)]
             if new else [])
    return "\n".join([
        first_prompt, "",
        "Your previous answer:", json.dumps(answer, ensure_ascii=False), "",
        "It has these problems:", *[f"- {x}" for x in problems], *extra, "",
        "Answer again for the whole window, fixing them.",
    ])


def _norm_words(ws):
    """Accept 'A) wǒ' as 'A' when Haiku copies the dictionary header into entry."""
    out = []
    for x in ws:
        if not CJK_RE.search(x["w"]):
            continue
        e = (x.get("entry") or "").strip()
        m = re.match(r"^([A-Fa-f])\)", e)
        out.append({**x, "entry": m.group(1).upper()} if m else x)
    return out


def _resolve_pinyin(src, g):
    override = (g.get("fixed_pinyin") or g.get("pinyin") or "").strip()
    return fullwidth(override) if override else fullwidth(src.get("pinyin", "").strip())


def window_problems(w, result, dic):
    got = result.get("cards") or []
    if len(got) != len(w) or [g.get("i") for g in got] != list(range(1, len(w) + 1)):
        return [f"Return exactly {len(w)} cards numbered i=1..{len(w)} in order."]
    listed = {y["word"] for c in w for y in c["words"]}
    out = []
    for n, (src, g) in enumerate(zip(w, got), 1):
        hanzi = src["hanzi"]
        english = g.get("english", "").strip()
        py = _resolve_pinyin(src, g)
        if not english:
            out.append(f"Card {n}: english must not be empty.")
        if not py:
            out.append(f"Card {n}: pinyin must not be empty.")
        elif not pinyin_fits(hanzi, py):
            out.append(f"Card {n}: pinyin {py!r} doesn't read the hanzi syllable by syllable (set fixed_pinyin).")
        ws = _norm_words(g.get("words", []))
        if "".join(x["w"] for x in ws) != cjk(hanzi):
            out.append(f"Card {n}: the words must spell {hanzi!r} in order.")
            continue
        wprobs, rows = _check_words(ws, dic, listed)
        out.extend(wprobs)
        if not wprobs and py and pinyin_fits(hanzi, py):
            for ch, card_s, entry_s in reading_mismatches(py, rows, hanzi):
                out.append(f"Card {n} ({ch}): pinyin reads {card_s}, but chosen entry reads {entry_s} (fix fixed_pinyin or entry).")
    return out


def _split_glued(w, dic):
    """Fallback for finalize_book: split a leftover non-dictionary compound into
    longest CC-CEDICT subwords, picking the entry matching pypinyin's reading."""
    out, i, n = [], 0, len(w)
    while i < n:
        hit = next((w[i:j] for j in range(n, i, -1) if (i, j) != (0, n) and dic.candidates(w[i:j])), None)
        piece = hit or w[i]
        cands = dic.candidates(piece) if hit else []
        if cands:
            want = word_pinyin(piece)
            idx = next((k for k, (pron, _) in enumerate(cands) if pron == want), 0)
            out.append({"w": piece, "entry": LETTERS[idx], "glosses": [1]})
        else:
            out.append({"w": piece, "entry": "", "glosses": []})
        i += len(piece)
    return out


# ---------------------------------------------------------------- finalize & build
def finalize_book(bdir, items, dic):
    clean = load_json(bdir / "passes" / "cleanup.json")
    decision = load_json(bdir / "passes" / "decision.json")
    grammar = load_json(bdir / "passes" / "grammar.json")
    cards = []
    for w in chunk_windows(items):
        wid = w[0]["id"]
        saved = clean.get(wid)
        keys = [c["id"] for c in w]
        raw_cards = (saved["raw"].get("cards") or []) if (saved and saved.get("keys") == keys) else None
        allow_blank = bool(saved and saved.get("attempt", 1) >= 2)
        valid_len = raw_cards is not None and len(raw_cards) == len(w)
        for idx, src in enumerate(w):
            g = raw_cards[idx] if valid_len else {}
            hanzi = src["hanzi"]
            py = _resolve_pinyin(src, g)
            english = g.get("english", "").strip()
            ws = _norm_words(g.get("words", []))
            if allow_blank and ws and "".join(x["w"] for x in ws) == cjk(hanzi):
                expanded = []
                for x in ws:
                    if x.get("entry") != "NAME" and not dic.candidates(x["w"]) and dic.glued(x["w"]):
                        expanded.extend(_split_glued(x["w"], dic))
                    else:
                        expanded.append(x)
                ws = expanded
            wprobs = []
            if ws and "".join(x["w"] for x in ws) == cjk(hanzi):
                wprobs, words = _check_words(ws, dic, allow_blank=allow_blank)
            else:
                words = dic.default_words(hanzi)
                if ws:
                    wprobs = ["words don't spell the hanzi"]

            fail = []
            if raw_cards is None:
                fail.append("not annotated yet")
            elif not valid_len:
                fail.append("wrong card count returned")
            if not english:
                fail.append("no English")
            if not py or not pinyin_fits(hanzi, py):
                fail.append("pinyin doesn't fit the hanzi")
            if "".join(x["word"] for x in words) != cjk(hanzi):
                fail.append("words don't spell the hanzi")
            elif wprobs:
                fail.extend(wprobs)
            elif mism := reading_mismatches(py, words, hanzi):
                fail.append("readings differ from pinyin: " + ", ".join(f"{ch} {p}/{e}" for ch, p, e in mism))

            lv, has_name, learnable = sentence_level(words)
            dec = decision.get(src["id"])
            needs_gram = bool(g.get("needs_grammar"))
            skip_reason = None if learnable else "nothing to learn"
            if dec and dec.get("hanzi") == hanzi:
                needs_gram = bool(dec.get("needs_grammar"))
                if dec.get("is_junk"):
                    skip_reason = "decision: boilerplate/unlearnable"
            card = {
                "id": src["id"],
                "chapter_index": src["chapter_index"],
                "chapter": src["chapter"],
                "hanzi": hanzi,
                "pinyin": py,
                "english": english,
                "words": words,
                "level": lv,
                "has_name": has_name,
                "needs_grammar": needs_gram,
                "grammar_focus": g.get("grammar_focus", "").strip(),
                "skip": skip_reason,
                "fail": "; ".join(fail) or None,
            }
            gram = grammar.get(src["id"])
            if gram and gram.get("note") and gram.get("hanzi") == hanzi:
                card["grammar"] = gram["note"]
            cards.append(card)
    write_json(bdir / "cards.json", cards, ensure_ascii=False, indent=1)
    return cards


def _deck_id(name):
    return int(hashlib.sha1(name.encode()).hexdigest()[:12], 16)


def build_ebook_decks(cards, slug, book_title, out_dir=DECKS_DIR):
    """Build BOTH <slug>_chapters.apkg (narrative order) and <slug>_hsk.apkg (flat, ordered by HSK, tagged)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ch_decks = {}
    hsk_deck = genanki.Deck(_deck_id(f"{book_title} (HSK)"), f"{book_title} (HSK)")
    seen_hsk = set()
    pending_hsk = []
    ch_counts, hsk_counts = Counter(), Counter()

    for seq, c in enumerate(cards):
        if c.get("skip") or c.get("fail"):
            continue
        band = level_name(c["level"])
        ch_name = f"{book_title}::{c['chapter_index']:02d} {c['chapter']}"
        if ch_name not in ch_decks:
            ch_decks[ch_name] = genanki.Deck(_deck_id(ch_name), ch_name)
        source_line = f"{book_title} · {c['chapter']} ({c['id']})"
        fields = [mark_names(c), html.escape(c["pinyin"]), html.escape(c["english"]),
                  breakdown_table(c), source_line]
        tags = [f"book::{slug}", f"chapter::{c['chapter_index']:02d}", f"level::{band}"]
        if c.get("grammar"):
            tags.append("grammar")

        # 1. Chapter-order deck (exact narrative sequence)
        ch_decks[ch_name].add_note(genanki.Note(
            model=EBOOK_MODEL, fields=fields,
            guid=genanki.guid_for("ebook_ch", slug, c["id"]), tags=tags,
        ))
        ch_counts[ch_name] += 1

        # 2. Flat HSK-ordered deck (tagged with level::HSK2/3/4/5+, deduplicated by CJK text)
        key = cjk(c["hanzi"])
        if key not in seen_hsk:
            seen_hsk.add(key)
            note = genanki.Note(
                model=EBOOK_MODEL, fields=fields,
                guid=genanki.guid_for("ebook_hsk", slug, key), tags=tags,
            )
            pending_hsk.append((c["level"], seq, note))
            hsk_counts[band] += 1

    pending_hsk.sort(key=lambda x: (x[0], x[1]))
    for _, _, note in pending_hsk:
        hsk_deck.add_note(note)

    ch_path = out_dir / f"{slug}_chapters.apkg"
    genanki.Package(list(ch_decks.values())).write_to_file(str(ch_path))
    print(f"wrote {ch_path} ({sum(ch_counts.values())} cards across {len(ch_decks)} chapters)")

    hsk_path = out_dir / f"{slug}_hsk.apkg"
    genanki.Package([hsk_deck]).write_to_file(str(hsk_path))
    parts = ", ".join(f"{b}={hsk_counts[b]}" for b in ("HSK2", "HSK3", "HSK4", "HSK5", "HSK6", "HSK7-9"))
    print(f"wrote {hsk_path} ({len(pending_hsk)} cards: {parts})")
    return ch_path, hsk_path


# ---------------------------------------------------------------- CLI
def _parse_range(spec):
    out = set()
    for part in spec.split(","):
        if "-" in part:
            a, b = map(int, part.split("-", 1))
            out.update(range(a, b + 1))
        else:
            out.add(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epub", type=Path, help="path to .epub file")
    ap.add_argument("--slug", help="folder/output slug (default: derived from filename)")
    ap.add_argument("--title", help="override book title")
    ap.add_argument("--chapters", help="1-based chapter selection, e.g. '1' or '1-3'")
    ap.add_argument("--split-sections", action="store_true",
                    help="split chapters on standalone section headings (一, 二, ...)")
    ap.add_argument("--include-front", action="store_true", help="include preface/front matter")
    ap.add_argument("--limit", type=int, help="process only the first N sentences (runs synchronously)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--backend", default=HAIKU_BACKEND)
    ap.add_argument("--grammar-backend", default=SONNET_BACKEND)
    ap.add_argument("--no-grammar", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=DECKS_DIR)
    args = ap.parse_args()

    select = _parse_range(args.chapters) if args.chapters else None
    book_title, chapters = parse_epub(args.epub, include_front=args.include_front,
                                      select=select, split_sections=args.split_sections)
    if args.title:
        book_title = args.title
    slug = args.slug or re.sub(r"[^\w\u4e00-\u9fff]+", "_", book_title).strip("_")
    bdir = BOOKS_DIR / slug
    (bdir / "passes").mkdir(parents=True, exist_ok=True)
    write_json(bdir / "chapters.json", {"title": book_title, "chapters": chapters},
               ensure_ascii=False, indent=1)

    dic = dict_for("mc")
    items = build_items(chapters, dic)
    if args.limit:
        items = items[:args.limit]
    wins = chunk_windows(items)
    print(f"{book_title} ({slug}): {len(chapters)} chapters, {len(items)} sentences, {len(wins)} windows",
          file=sys.stderr)

    if args.dry_run:
        print(SYSTEM)
        for w in wins[:2]:
            print(f"--- {w[0]['id']}\n{window_prompt(items, w, dic, book_title)}")
        return

    sync = bool(args.limit)
    if not args.build_only:
        # 1. Haiku annotation + 1 re-ask
        cpath = bdir / "passes" / "cleanup.json"
        saved = load_json(cpath)
        win_by_id = {w[0]["id"]: w for w in wins}
        reqs = []
        for w in wins:
            wid, keys = w[0]["id"], [c["id"] for c in w]
            s = saved.get(wid)
            if not s or s.get("keys") != keys or s.get("version") != PROMPT_VERSION:
                reqs.append(llm.Request(wid, SYSTEM, window_prompt(items, w, dic, book_title), SCHEMA))
        print(f"== annotate (Haiku 5.5): {len(reqs)} of {len(wins)} windows", flush=True)

        attempt = [1]

        def save_clean(results):
            unclaimed = []
            for wid, res in results.items():
                if wid not in win_by_id:
                    unclaimed.append(wid)
                    continue
                saved[wid] = {
                    "keys": [c["id"] for c in win_by_id[wid]], "version": PROMPT_VERSION,
                    "attempt": attempt[0], "model": args.backend, "raw": res,
                }
            write_json(cpath, saved, ensure_ascii=False, indent=1, sort_keys=True)
            return unclaimed

        h_backend = llm.sync_backend(args.backend) if sync else args.backend
        llm.run(reqs, h_backend, save_clean, effort="low", jobs=args.jobs,
                state=state_path(f"ebook_cleanup_{slug}.json"))

        reask_reqs = []
        for w in wins:
            wid, keys = w[0]["id"], [c["id"] for c in w]
            s = saved.get(wid)
            if not s or s.get("keys") != keys or s.get("version") != PROMPT_VERSION or s.get("attempt", 1) >= 2:
                continue
            if probs := window_problems(w, s["raw"], dic):
                first = window_prompt(items, w, dic, book_title)
                reask_reqs.append(llm.Request(wid, SYSTEM, reask_prompt(first, w, s["raw"], probs, dic), SCHEMA))
        print(f"== re-ask (Haiku 5.5): {len(reask_reqs)} windows", flush=True)
        if reask_reqs:
            attempt[0] = 2
            llm.run(reask_reqs, h_backend, save_clean, effort="low", jobs=args.jobs,
                    state=state_path(f"ebook_reask_{slug}.json"))

        cards = finalize_book(bdir, items, dic)

        # 2. Sonnet grammar notes
        if not args.no_grammar:
            gpath = bdir / "passes" / "grammar.json"
            gdone = load_json(gpath)
            greqs, ginfo = [], {}
            for i, c in enumerate(cards):
                if not c["needs_grammar"] or c["skip"] or c.get("fail"):
                    continue
                if (gdone.get(c["id"]) or {}).get("hanzi") == c["hanzi"]:
                    continue
                pc = cards[i - 1] if i and cards[i - 1]["chapter_index"] == c["chapter_index"] else None
                nc = cards[i + 1] if i + 1 < len(cards) and cards[i + 1]["chapter_index"] == c["chapter_index"] else None
                prev_note = ((gdone.get(pc["id"]) or {}).get("note")
                             or (pc["grammar_focus"] if pc and pc.get("needs_grammar") else "")) if pc else ""
                ginfo[c["id"]] = c
                greqs.append(llm.Request(
                    c["id"], GRAMMAR_SYSTEM,
                    grammar_prompt(c, pc["hanzi"] if pc else "", nc["hanzi"] if nc else "", prev_note),
                    GRAMMAR_SCHEMA,
                ))
            print(f"== grammar (Sonnet 5.5): {len(greqs)} cards", flush=True)

            def save_gram(results):
                unclaimed = []
                for cid, v in results.items():
                    if cid not in ginfo:
                        unclaimed.append(cid)
                        continue
                    gdone[cid] = {"hanzi": ginfo[cid]["hanzi"], "note": v["note"].strip()}
                write_json(gpath, gdone, ensure_ascii=False, indent=1, sort_keys=True)
                return unclaimed

            g_backend = llm.sync_backend(args.grammar_backend) if sync else args.grammar_backend
            llm.run(greqs, g_backend, save_gram, effort="low", jobs=args.jobs,
                    state=state_path(f"ebook_grammar_{slug}.json"))

    cards = finalize_book(bdir, items, dic)
    kept = sum(not c["skip"] and not c["fail"] for c in cards)
    failed = sum(bool(c["fail"]) for c in cards)
    print(f"== finalized: {kept} kept, {failed} failed (of {len(cards)})", flush=True)
    build_ebook_decks(cards, slug, book_title, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
