#!/usr/bin/env python3
"""Ebook (.epub) -> Reading-only Anki decks (both chapter-order and HSK-levelled).

usage:
  ebook.py path/to/book.epub [--slug NAME] [--title TITLE]
           [--chapters 1-10] [--limit N] [--dry-run] [--no-grade] [--no-grammar] [--build-only]
"""
import argparse
import html
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_grade
import llm
from annotate import (
    ANNOTATION_SCHEMA as SCHEMA, format_annotate_window, index_annotations,
    prompt_words, reask_prompt, resolve_annotated_card, run_annotate_windows, window_problems,
)
from decks import EBOOK_MODEL, SentenceDeckBuilder, format_band_counts, guid_for
from dictionary import dict_for, level_name
from grammar import collect_grammar_entries, known_grammar_text, run_grammar_pass, valid_note
from paths import CJK_RE, DECKS_DIR, ROOT, cjk, load_json, pass_path, state_path, write_json
from pinyin import normalize_text, pinyin_fits, prefetch_pinyin

BOOKS_DIR = ROOT / "books"
HAIKU_BACKEND = llm.HAIKU_BACKEND
SONNET_BACKEND = llm.SONNET_BACKEND
PROMPT_VERSION = 2
WINDOW_SIZE = 6
CONTEXT = 2
MAX_SENT_CJK = 48
MIN_SPLIT_CJK = 12

_SECTION_RE = re.compile(r"^(?:[一二三四五六七八九十百零]+|第[一二三四五六七八九十百零\d]+[章节回部])$")
_FRONT_TITLES = {"封面", "版权", "版权信息", "目录", "作者简介", "内容简介", "出版说明", "序", "序言", "前言", "引子", "致谢", "后记"}

SYSTEM = """You turn sentences from a Chinese novel into clean Reading flashcards for an English-speaking learner.

You receive a window of consecutive numbered sentences (#1..#N) from a chapter, with a few surrounding sentences for narrative context. Return EXACTLY one entry per numbered sentence, in order (matching `i`), keeping each sentence's hanzi unchanged.

For each sentence:
- i: the sentence's number (1..N).
- fixed_pinyin: "" when the given prefetched `pinyin` is already accurate. Otherwise write the full corrected pinyin line — fix wrong polyphone readings (e.g. 地 dì->de, 得 dé->de, 长 cháng->zhǎng, 还 hái->huán, 行 xíng->háng, 着 zhe->zháo, 了 le->liǎo), spoken numbers (1. -> Yī.), wrong neutral tones, proper-name capitalization (e.g. 陈清扬 -> Chén Qīngyáng), or broken word splits; do NOT rewrite the line for trivial spacing differences. Must match every character of hanzi and agree with your chosen dictionary entries.
- english: a natural English translation of EXACTLY this sentence (use context to resolve pronouns and tone, but never include content from neighbouring sentences).
- words: the sentence's Chinese words in order, spelling its Chinese characters exactly. Keep the given split where convincing and re-segment where not: split glued non-dictionary phrases (几张 -> 几 + 张) and compounds whose dictionary sense doesn't fit here (有用 -> 有 + 用). Use entry "NAME" for characters, surnames, places, or brands (e.g. 福贵, 家珍, 王二, 陈清扬). Otherwise pick the CC-CEDICT entry letter matching this sentence's reading and meaning, and ONLY the 1-2 gloss numbers that fit this sentence. Use entry "" when the word isn't in the dictionary.
- needs_grammar: true when an intermediate learner (~3000 words, who already knows """ + known_grammar_text() + """ when used normally) would struggle to map the words onto the sentence's STRUCTURE even with glosses and English (dropped subject/object/verb of saying, omitted conditional, non-English word order, clause used as a noun, unclear predicate, classical compression, or a known pattern used unusually). False if straightforward or only normal known patterns.
- grammar_focus: those structural issues or constructions in a few words, else ""."""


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
        if t := re.sub(r"\s+", " ", "".join(self.cur)).strip():
            self.blocks.append(t)
        self.cur = []

    def blocks_out(self):
        self._flush()
        return self.blocks


def _split_long_clause(sent):
    """Split an overlong sentence (> MAX_SENT_CJK) at internal '；'/'，' closest to the middle."""
    total = len(cjk(sent))
    if total <= MAX_SENT_CJK:
        return [sent]
    cands = [m.end() for m in re.finditer(r"[；，][”」』）)]*", sent)
             if MIN_SPLIT_CJK <= len(cjk(sent[:m.end()])) <= total - MIN_SPLIT_CJK]
    if not cands:
        return [sent]
    best = min(cands, key=lambda pos: abs(len(cjk(sent[:pos])) - total / 2))
    return _split_long_clause(sent[:best].strip()) + _split_long_clause(sent[best:].strip())


def split_paragraph(para):
    """Split a Chinese paragraph into study-sized sentences."""
    para = normalize_text(para)
    if not CJK_RE.search(para):
        return []
    merged = []
    for part in (s.strip() for s in re.split(r"(?<=[。！？…])(?=[”」』）)]*(?!$))", para)):
        if (m := re.match(r"^([”」』）)]+)(.*)$", part)) and merged:
            merged[-1] += m.group(1)
            part = m.group(2).strip()
        if part:
            merged.append(part)
    out = []
    for s in merged:
        if out and len(cjk(s)) < 4 and len(cjk(out[-1])) + len(cjk(s)) <= MAX_SENT_CJK:
            out[-1] += s
        else:
            out.append(s)
    return [p for s in out if CJK_RE.search(s) for p in _split_long_clause(s)]


def _split_sections(title, body):
    marks = [i for i, b in enumerate(body) if _SECTION_RE.match(b)]
    if len(marks) < 2:
        return [(title, body)]
    out = [(title, body[:marks[0]])] if marks[0] > 0 else []
    for k, start in enumerate(marks):
        if sec := body[start + 1:(marks[k + 1] if k + 1 < len(marks) else len(body))]:
            out.append((body[start], sec))
    return out


def parse_epub(epub_path, include_front=False, select=None, split_sections=False):
    """Parse an EPUB into (book_title, [{'index': int, 'title': str, 'sentences': [str]}])."""
    chapters, spine_idx = [], 0
    with zipfile.ZipFile(epub_path) as z:
        opf_path = ET.fromstring(z.read("META-INF/container.xml")).find(".//{*}rootfile").attrib["full-path"]
        opf = ET.fromstring(z.read(opf_path))
        manifest = {it.attrib["id"]: it.attrib["href"] for it in opf.findall(".//{*}manifest/{*}item")}
        title_el = opf.find(".//{*}title")
        book_title = normalize_text(title_el.text) if title_el is not None and title_el.text else Path(epub_path).stem
        for it in opf.findall(".//{*}spine/{*}itemref"):
            href = (Path(opf_path).parent / manifest[it.attrib["idref"]]).as_posix().lstrip("./")
            if href not in z.namelist():
                continue
            p = _HTMLExtractor()
            p.feed(z.read(href).decode("utf-8", errors="replace"))
            paras = [normalize_text(b) for b in p.blocks_out() if CJK_RE.search(b)]
            if not paras:
                continue
            heading = paras[0] if len(paras[0]) <= 30 and paras[0][-1] not in "。！？" else ""
            if not include_front and (sum(len(cjk(b)) for b in paras) < 400 or heading in _FRONT_TITLES):
                continue
            spine_idx += 1
            if select is not None and spine_idx not in select:
                continue
            body, title = (paras[1:] if heading else paras), heading or f"Chapter {spine_idx}"
            for sec_title, sec_body in (_split_sections(title, body) if split_sections else [(title, body)]):
                if sents := [s for para in sec_body for s in split_paragraph(para)]:
                    chapters.append({"index": len(chapters) + 1, "title": sec_title, "sentences": sents})
    return book_title, chapters


# ---------------------------------------------------------------- windows, finalize & build
def build_items(chapters, dic):
    items = []
    for ch in chapters:
        seq = 0
        for s in ch["sentences"]:
            info = dic.filter_cue({"start": 0.0, "end": 1.0, "hanzi": s, "pinyin_ocr": ""})
            if not info["skip"]:
                seq += 1
                items.append({
                    "id": f"ch{ch['index']:02d}_{seq:04d}", "chapter_index": ch["index"], "chapter": ch["title"],
                    "hanzi": s, "pinyin": prefetch_pinyin(s, dic), "level": info["level"], "words": info["words"],
                })
    return items


def chunk_windows(items, size=WINDOW_SIZE):
    out, cur = [], []
    for it in items:
        if cur and (cur[-1]["chapter_index"] != it["chapter_index"] or len(cur) >= size):
            out.append(cur)
            cur = []
        cur.append(it)
    return out + ([cur] if cur else [])


def window_prompt(all_items, w, dic, book_title, idx=None):
    i = all_items.index(w[0]) if idx is None else idx
    ch = w[0]["chapter_index"]
    before = [c for c in all_items[max(0, i - CONTEXT):i] if c["chapter_index"] == ch]
    after = [c for c in all_items[i + len(w):i + len(w) + CONTEXT] if c["chapter_index"] == ch]
    return format_annotate_window(w, dic, f"Book: {book_title} — {w[0]['chapter']}", before=before, after=after)


def finalize_book(bdir, items, dic):
    clean = load_json(pass_path(bdir, "cleanup.json"))
    decision = load_json(pass_path(bdir, "decision.json"))
    grammar = load_json(pass_path(bdir, "grammar.json"))
    by_id = index_annotations(clean)
    cards = []
    for src in items:
        found = src["id"] in by_id
        g, att, err = by_id.get(src["id"], ({}, 1, None))
        base = resolve_annotated_card(
            src, g, dic, found=found, allow_blank=(att >= 2),
            grammar_entry=None, extra_fails=((err,) if err else ()),
        )
        skip_reason = None if base.pop("learnable") else "nothing to learn"
        if (dec := decision.get(src["id"])) and dec.get("hanzi") == src["hanzi"]:
            base["needs_grammar"] = bool(dec.get("needs_grammar"))
            if dec.get("is_junk"):
                skip_reason = "decision: boilerplate/unlearnable"
        if note := valid_note(grammar.get(src["id"]), base["hanzi"], needs_grammar=base["needs_grammar"]):
            base["grammar"] = note
        cards.append({"chapter_index": src["chapter_index"], "chapter": src["chapter"], "skip": skip_reason, **base})
    write_json(bdir / "cards.json", cards, ensure_ascii=False, indent=1)
    return cards


def build_ebook_decks(cards, slug, book_title, out_dir=DECKS_DIR):
    """Build BOTH <slug>_chapters.apkg (narrative order) and <slug>_hsk.apkg (flat, HSK-ordered)."""
    hsk_name = f"{book_title} (HSK)"
    ch_b = SentenceDeckBuilder(sort_by_level=False, dedupe=False)
    hsk_b = SentenceDeckBuilder(sort_by_level=True, dedupe=True)
    hsk_b.ensure_deck(hsk_name)
    esc_book = html.escape(book_title)
    for c in cards:
        if c.get("skip") or c.get("fail"):
            continue
        src = f"{esc_book} · {html.escape(c['chapter'])} ({html.escape(c['id'])})"
        tags = [f"book::{slug}", f"chapter::{c['chapter_index']:02d}", f"level::{level_name(c['level'])}"] + ["grammar"] * bool(c.get("grammar"))
        key = cjk(c["hanzi"])
        ch_b.add_card(f"{book_title}::{c['chapter_index']:02d} {c['chapter']}", c, model=EBOOK_MODEL,
                      guid=guid_for("ebook_ch", slug, c["id"]), source_line=src, tags=tags, include_audio=False)
        hsk_b.add_card(hsk_name, c, model=EBOOK_MODEL, guid=guid_for("ebook_hsk", slug, key),
                       source_line=src, tags=tags, include_audio=False, dedupe_key=key)
    ch_path = ch_b.write(out_dir / f"{slug}_chapters.apkg")
    hsk_path = hsk_b.write(out_dir / f"{slug}_hsk.apkg")
    print(f"wrote {ch_path} ({ch_b.count()} cards across {len(ch_b.decks)} chapters)")
    print(f"wrote {hsk_path} ({hsk_b.count()} cards: {format_band_counts(hsk_b.band_counts, hsk_name)})")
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


EBOOK_STAGES = ("annotate", "grade", "grade-grammar", "grade-junk", "grammar", "build")


def resolve_ebook_stages(*, stages_arg=None, build_only=False, no_grade=False, no_grammar=False):
    if stages_arg:
        chosen = {s.strip() for s in stages_arg.split(",") if s.strip()}
        if bad := sorted(chosen - set(EBOOK_STAGES)):
            raise ValueError(f"unknown stage(s) {bad}; valid: {', '.join(EBOOK_STAGES)}")
        if not chosen:
            raise ValueError("specify at least one stage")
    elif build_only:
        chosen = {"build"}
    else:
        chosen = {"annotate", "grade", "grammar", "build"}
        if no_grade:
            chosen.discard("grade")
        if no_grammar:
            chosen.discard("grammar")
    if "grade" in chosen:
        chosen.update(("grade-grammar", "grade-junk"))
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epub", type=Path, help="path to .epub file or existing books/<slug> directory")
    ap.add_argument("--slug")
    ap.add_argument("--title")
    ap.add_argument("--chapters", help="1-based chapter selection, e.g. '1' or '1-3'")
    ap.add_argument("--split-sections", action="store_true")
    ap.add_argument("--include-front", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--backend", default=HAIKU_BACKEND)
    ap.add_argument("--grammar-backend", default=SONNET_BACKEND)
    ap.add_argument("--stages",
                    help="comma-separated stages to run explicitly (annotate,grade,grade-grammar,grade-junk,grammar,build)")
    ap.add_argument("--no-grade", action="store_true", help="skip Gemini Decision 2 grammar/junk grading")
    ap.add_argument("--no-grammar", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=DECKS_DIR)
    args = ap.parse_args()

    if args.stages and (args.build_only or args.no_grade or args.no_grammar):
        ap.error("--stages cannot be combined with --build-only, --no-grade, or --no-grammar")
    active = resolve_ebook_stages(
        stages_arg=args.stages, build_only=args.build_only,
        no_grade=args.no_grade, no_grammar=args.no_grammar,
    )

    if args.epub.is_dir() and (args.epub / "chapters.json").exists():
        saved_ch = load_json(args.epub / "chapters.json")
        book_title = args.title or saved_ch["title"]
        chapters = saved_ch["chapters"]
        slug = args.slug or args.epub.name
        bdir = args.epub
    else:
        book_title, chapters = parse_epub(args.epub, include_front=args.include_front,
                                          select=_parse_range(args.chapters) if args.chapters else None,
                                          split_sections=args.split_sections)
        book_title = args.title or book_title
        slug = args.slug or re.sub(r"[^\w\u4e00-\u9fff]+", "_", book_title).strip("_")
        bdir = BOOKS_DIR / slug
        write_json(bdir / "chapters.json", {"title": book_title, "chapters": chapters}, ensure_ascii=False, indent=1)

    dic = dict_for("mc")
    items = build_items(chapters, dic)[:args.limit]
    idx_by_id = {c["id"]: i for i, c in enumerate(items)}
    wins = chunk_windows(items)
    print(f"{book_title} ({slug}): {len(chapters)} chapters, {len(items)} sentences, {len(wins)} windows", file=sys.stderr)
    if args.dry_run:
        print(SYSTEM)
        for w in wins[:2]:
            print(f"--- {w[0]['id']}\n{window_prompt(items, w, dic, book_title, idx_by_id[w[0]['id']])}")
        return

    sync = bool(args.limit)
    if "annotate" in active:
        cpath = pass_path(bdir, "cleanup.json")
        run_annotate_windows(
            wins, lambda w: window_prompt(items, w, dic, book_title, idx_by_id[w[0]["id"]]),
            SYSTEM, cpath, load_json(cpath), dic, version=PROMPT_VERSION,
            backend=llm.resolve_backend(args.backend, sync=sync), jobs=args.jobs,
            state=state_path(f"ebook_cleanup_{slug}.json"), reask_state=state_path(f"ebook_reask_{slug}.json"),
            model_tag=args.backend, label="annotate (Haiku 5.5)", reask_label="re-ask (Haiku 5.5)",
        )
        finalize_book(bdir, items, dic)

    grade_checks = tuple(c for c in ("grammar", "junk") if f"grade-{c}" in active)
    if grade_checks:
        decision_grade.grade_dirs([bdir], checks=grade_checks, is_ebook=True, jobs=args.jobs)
        finalize_book(bdir, items, dic)

    if "grammar" in active:
        cards = finalize_book(bdir, items, dic)
        gpath = pass_path(bdir, "grammar.json")
        gentries = collect_grammar_entries(
            cards, gpath, same_group=lambda a, b: a["chapter_index"] == b["chapter_index"],
        )
        print(f"== grammar (Sonnet 5.5): {len(gentries)} cards", flush=True)
        run_grammar_pass(
            gentries, llm.resolve_backend(args.grammar_backend, sync=sync),
            effort="low", jobs=args.jobs, state=state_path(f"ebook_grammar_{slug}.json"),
        )

    cards = finalize_book(bdir, items, dic)
    print(f"== finalized: {sum(not c['skip'] and not c['fail'] for c in cards)} kept, "
          f"{sum(bool(c['fail']) for c in cards)} failed (of {len(cards)})", flush=True)
    if "build" in active:
        build_ebook_decks(cards, slug, book_title, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
