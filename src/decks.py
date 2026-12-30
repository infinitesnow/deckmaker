"""Unified Anki card output formatters (sentence cards & multi-example word cards)
and shared .apkg packaging helpers.

Used by build_deck.py (MC/Peppa sentence decks), ebook.py (EPUB sentence decks),
and vocab_deck.py (drama multi-example word decks).
"""
import hashlib
import html
import re
from collections import Counter
from pathlib import Path

import genanki

from dictionary import HSK_BANDS, UNKNOWN, exact_hsk_level, level_name
from media import slice_clips, youtube_url
from paths import cjk

guid_for = genanki.guid_for

# ---------------------------------------------------------------- CSS & shared HTML primitives
CSS = """
.card { font-family: "Noto Sans CJK SC", "PingFang SC", sans-serif;
        font-size: 22px; text-align: center; color: #222; background: #fff; }
.hanzi { font-size: 40px; line-height: 1.4; }
.pinyin { color: #3a6ea5; margin-top: 8px; }
.english { color: #444; margin-top: 8px; font-size: 20px; }
.name { color: #e07b00; }
.source { color: #999; font-size: 13px; margin-top: 14px; }
.source a { color: inherit; text-decoration: underline; }
table.breakdown { margin: 14px auto 0; border-collapse: collapse; font-size: 17px; }
table.breakdown td { border-bottom: 1px solid #ddd; padding: 3px 10px; text-align: left; }
table.breakdown td.lv { color: #888; font-size: 14px; }
.grammar { margin: 12px auto 0; max-width: 34em; text-align: left; font-size: 17px;
           line-height: 1.45; color: #333; border-top: 1px solid #ddd; padding-top: 8px; }
.word-note { margin: 10px auto 0; max-width: 34em; font-size: 16px; line-height: 1.45;
             color: #444; background: #f6f6f6; border-radius: 6px; padding: 6px 10px; text-align: left; }
.nightMode.card, .nightMode .card { color: #e8e8e8; background: #1e1e1e; }
.nightMode .pinyin { color: #7eb6ff; }
.nightMode .english { color: #d8d8d8; }
.nightMode .name { color: #ffab40; }
.nightMode .source { color: #9a9a9a; }
.nightMode table.breakdown td { border-bottom-color: #3a3a3a; }
.nightMode table.breakdown td.lv { color: #9a9a9a; }
.nightMode .grammar { color: #d8d8d8; border-top-color: #3a3a3a; }
.nightMode .word-note { color: #d8d8d8; background: #2a2a2a; }
"""

VOCAB_CSS = CSS + """
.target-word { font-size: 46px; font-weight: bold; margin-bottom: 10px; color: #1a1a1a; }
.target-meta { font-size: 19px; color: #3a6ea5; margin-bottom: 10px; }
.target-meta .gloss { color: #333; }
.target-meta .lv { color: #888; font-size: 15px; margin-left: 6px; }
.word-note { margin: 8px auto 0; max-width: 34em; font-size: 16px; line-height: 1.45;
             color: #444; background: #f6f6f6; border-radius: 6px; padding: 6px 10px; text-align: left; }
.hl { background: #fff0a8; color: #1a1a1a; border-radius: 3px; padding: 0 2px; }
.examples-front { text-align: left; max-width: 28em; margin: 10px auto 0; }
.ex-front { font-size: 28px; line-height: 1.5; padding: 7px 0; border-bottom: 1px solid #eee; }
.ex-front:last-child { border-bottom: none; }
.examples-back { text-align: left; max-width: 36em; margin: 12px auto 0; }
.ex-block { padding: 10px 0; border-bottom: 1px solid #ddd; }
.ex-block:last-child { border-bottom: none; }
.ex-hanzi { font-size: 26px; line-height: 1.4; }
.ex-pinyin { color: #3a6ea5; font-size: 17px; margin-top: 3px; }
.ex-english { color: #333; font-size: 17px; margin-top: 3px; }
.ex-audio { margin-right: 6px; }
details.bd { margin-top: 6px; font-size: 15px; color: #666; }
details.bd summary { cursor: pointer; }
table.breakdown { margin: 6px 0 0; font-size: 15px; }
table.breakdown tr.target { background: #fff4cc; color: #1a1a1a; font-weight: bold; }
.listen-count { font-size: 16px; color: #777; margin-top: 6px; }

.nightMode .target-word { color: #f5f5f5; }
.nightMode .target-meta { color: #7eb6ff; }
.nightMode .target-meta .gloss { color: #dcdcdc; }
.nightMode .target-meta .lv { color: #a0a0a0; }
.nightMode .word-note { color: #d8d8d8; background: #2a2a2a; }
.nightMode .hl { background: #5a4400; color: #fff0a8; }
.nightMode .ex-front { border-bottom-color: #3a3a3a; }
.nightMode .ex-block { border-bottom-color: #3a3a3a; }
.nightMode .ex-pinyin { color: #7eb6ff; }
.nightMode .ex-english { color: #dcdcdc; }
.nightMode details.bd { color: #aaa; }
.nightMode table.breakdown tr.target { background: #4a3800; color: #fff0a8; }
.nightMode .listen-count { color: #aaa; }
"""


def deck_id(name):
    return int(hashlib.sha1(name.encode()).hexdigest()[:12], 16)


def mark_names(card):
    """Return `card['hanzi']` with name words wrapped in span.name (single-pass, longest first)."""
    names = sorted({w["word"] for w in card["words"] if w["is_name"]}, key=len, reverse=True)
    escaped = html.escape(card["hanzi"])
    if not names:
        return escaped
    pat = re.compile("|".join(re.escape(html.escape(nm)) for nm in names))
    return pat.sub(lambda m: f"<span class='name'>{m.group(0)}</span>", escaped)


def highlight_target(hanzi_html, target):
    """Wrap occurrences of `target` outside HTML tags in <span class='hl'>."""
    if not target:
        return hanzi_html
    pat = re.escape(html.escape(target))
    return "".join(
        re.sub(pat, lambda m: f"<span class='hl'>{m.group(0)}</span>", p) if i % 2 == 0 else p
        for i, p in enumerate(re.split(r"(<[^>]+>)", hanzi_html))
    )


def highlight_targets(hanzi_html, targets):
    """Wrap occurrences of any target in `targets` (longest first) outside HTML tags."""
    uniq = sorted({t for t in targets if t}, key=len, reverse=True)
    if not uniq:
        return hanzi_html
    pat = re.compile("|".join(re.escape(html.escape(t)) for t in uniq))
    return "".join(
        pat.sub(lambda m: f"<span class='hl'>{m.group(0)}</span>", p) if i % 2 == 0 else p
        for i, p in enumerate(re.split(r"(<[^>]+>)", hanzi_html))
    )


def format_hsk_badge(lv, *, unknown_label="—", zero_label="—"):
    return unknown_label if lv == UNKNOWN else zero_label if lv <= 0 else f"HSK{'7-9' if lv == 7 else lv}"


def grammar_html(note):
    return f"<div class='grammar'>{html.escape(note).replace(chr(10), '<br>')}</div>" if note else ""


def breakdown_table(card, *, target=None, include_grammar=True):
    """Render the word-by-word breakdown HTML table (and optional grammar block)."""
    rows, seen = [], set()
    for w in card["words"]:
        if w["word"] in seen:
            continue
        seen.add(w["word"])
        ex_lv = w["exact_level"] if "exact_level" in w else exact_hsk_level(w["word"])
        lv = "name" if (w["is_name"] and ex_lv == UNKNOWN) else format_hsk_badge(ex_lv)
        word = f"<span class='name'>{html.escape(w['word'])}</span>" if w["is_name"] else html.escape(w["word"])
        cls = " class='target'" if target and (w["word"] == target or target in w["word"]) else ""
        rows.append(f"<tr{cls}><td>{word}</td><td>{html.escape(w['pinyin'])}</td>"
                    f"<td class='lv'>{lv}</td><td>{html.escape(w['gloss'])}</td></tr>")
    return "<table class='breakdown'>" + "".join(rows) + "</table>" + (
        grammar_html(card.get("grammar")) if include_grammar else "")


def format_timestamp(seconds, *, compact=False):
    h, rem = divmod(max(0, int(float(seconds))), 3600)
    m, s = divmod(rem, 60)
    return (f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}") if compact else f"{h:02d}:{m:02d}:{s:02d}"


def format_video_source(deck_name, vid, title, card):
    """Format a video card footer with clickable YouTube title and @HH:MM:SS cue links."""
    start_s = card.get("start")
    if start_s is None and card.get("sources"):
        start_s = float(card["sources"][0][0])
    title_link = f"<a href='{html.escape(youtube_url(vid, start_s), quote=True)}'>{html.escape(title or vid)}</a>"
    at_links = " ".join(
        f"<a href='{html.escape(youtube_url(vid, k), quote=True)}'>@{format_timestamp(k)}</a>"
        for k, _, _ in card.get("sources", [])
    )
    parts = [html.escape(deck_name), title_link, *([at_links] if at_links else [])]
    return " · ".join(parts) + (f"<br>Original: {html.escape(card['hanzi_orig'])}" if "hanzi_orig" in card else "")


def slow_deck_path(out_path, speed=0.5):
    p = Path(out_path)
    return p.with_name(f"{p.stem}_{speed:g}x{p.suffix}")


def format_band_counts(counts, deck_name=None):
    return ", ".join(f"{b}={counts.get(b if deck_name is None else (deck_name, b), 0)}" for b in HSK_BANDS)


# ---------------------------------------------------------------- shared packaging primitives
class ClipQueue:
    """Queues audio slice jobs for a deck build and returns Anki [sound:...] tags."""

    def __init__(self, speed=1.0):
        self.speed = speed
        self.clips = []
        self.media = []
        self.suffix = f"_{str(speed).replace('.', '')}x" if speed != 1.0 else ""

    def add(self, audio_path, start, end, clip_path):
        clip_path = Path(clip_path)
        self.clips.append((audio_path, start, end, clip_path, self.speed))
        self.media.append(str(clip_path))
        return f"[sound:{clip_path.name}]"

    def slice_all(self, jobs=8):
        slice_clips(self.clips, workers=jobs)


def write_apkg(decks, out_path, media=()):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pkg = genanki.Package(list(decks))
    if media:
        pkg.media_files = sorted(set(media))
    pkg.write_to_file(str(out_path))
    return out_path


def build_with_slow(build_fn, out_path, *, include_slow=True, slow_speed=0.5):
    out_path = Path(out_path)
    build_fn(out_path, 1.0)
    if include_slow:
        build_fn(slow_deck_path(out_path, slow_speed), slow_speed)


# ---------------------------------------------------------------- Sentence card formatter & builder
SENTENCE_FIELDS = [{"name": n} for n in ("Hanzi", "Pinyin", "English", "Breakdown", "Audio", "Source")]
EBOOK_FIELDS = [{"name": n} for n in ("Hanzi", "Pinyin", "English", "Breakdown", "Source")]
SENTENCE_BACK = "<div class='pinyin'>{{Pinyin}}</div><div class='english'>{{English}}</div>{{Breakdown}}<div class='source'>{{Source}}</div>"

LISTEN_MODEL = genanki.Model(1607392401, "Mandarin Corner Listening", fields=SENTENCE_FIELDS, css=CSS, templates=[{
    "name": "Listening", "qfmt": "{{Audio}}<div style='font-size:50px'>&#128266;</div>",
    "afmt": "{{Audio}}<hr id=answer><div class='hanzi'>{{Hanzi}}</div>" + SENTENCE_BACK}])
READ_MODEL = genanki.Model(1607392402, "Mandarin Corner Reading", fields=SENTENCE_FIELDS, css=CSS, templates=[{
    "name": "Reading", "qfmt": "<div class='hanzi'>{{Hanzi}}</div>",
    "afmt": "<div class='hanzi'>{{Hanzi}}</div><hr id=answer>{{Audio}}" + SENTENCE_BACK}])
EBOOK_MODEL = genanki.Model(1607392411, "Ebook Reading", fields=EBOOK_FIELDS, css=CSS, templates=[{
    "name": "Reading", "qfmt": "<div class='hanzi'>{{Hanzi}}</div>",
    "afmt": "<div class='hanzi'>{{Hanzi}}</div><hr id=answer>" + SENTENCE_BACK}])


def format_sentence_fields(card, source_line, *, sound="", include_audio=True):
    """Format one sentence card dict into Anki note fields."""
    base = [mark_names(card), html.escape(card["pinyin"]), html.escape(card["english"]), breakdown_table(card)]
    return [*base, sound, source_line] if include_audio else [*base, source_line]


class SentenceDeckBuilder:
    """Shared Anki .apkg builder for sentence-level flashcards (video Listening/Reading & ebooks)."""

    def __init__(self, *, speed=1.0, sort_by_level=True, dedupe=True):
        self.speed = speed
        self.sort_by_level = sort_by_level
        self.dedupe = dedupe
        self.clips = ClipQueue(speed)
        self.decks = {}
        self.pending = {}
        self.seen = {}
        self.band_counts = Counter()
        self._seq = 0

    def ensure_deck(self, full_name):
        if full_name not in self.decks:
            self.decks[full_name] = genanki.Deck(deck_id(full_name), full_name)
            self.pending[full_name] = []
            self.seen[full_name] = set()
        return self.decks[full_name]

    def add_card(self, full_name, card, *, model, guid, source_line, tags,
                 sound="", clip=None, include_audio=True, dedupe_key=None):
        self.ensure_deck(full_name)
        key = cjk(card["hanzi"]) if dedupe_key is None else dedupe_key
        if self.dedupe and key in self.seen[full_name]:
            return False
        self.seen[full_name].add(key)
        if clip is not None:
            sound = self.clips.add(*clip)
        note = genanki.Note(model=model, fields=format_sentence_fields(
            card, source_line, sound=sound, include_audio=include_audio), guid=guid, tags=tags)
        self.pending[full_name].append((card["level"], self._seq, note))
        self.band_counts[(full_name, level_name(card["level"]))] += 1
        self._seq += 1
        return True

    def count(self, full_name=None):
        return sum(map(len, self.pending.values())) if full_name is None else len(self.pending.get(full_name, ()))

    def write(self, out_path, *, jobs=8):
        for name, items in self.pending.items():
            for _, _, note in (sorted(items, key=lambda x: (x[0], x[1])) if self.sort_by_level else items):
                self.decks[name].add_note(note)
        self.clips.slice_all(jobs=jobs)
        return write_apkg(self.decks.values(), out_path, self.clips.media)


# ---------------------------------------------------------------- Word card formatter & builder
VOCAB_FIELDS = [{"name": n} for n in ("Word", "WordMeta", "ExamplesFront", "ExamplesBack", "Audio", "Source")]
VOCAB_BACK = ("<div class='target-word'>{{Word}}</div><div class='target-meta'>{{WordMeta}}</div>"
              "<hr id=answer><div class='examples-back'>{{ExamplesBack}}</div><div class='source'>{{Source}}</div>")
VOCAB_READ_MODEL = genanki.Model(1607392431, "Drama Vocab Reading (Multi-Example)", fields=VOCAB_FIELDS, css=VOCAB_CSS,
    templates=[{"name": "Reading", "qfmt": "<div class='target-word'>{{Word}}</div><div class='examples-front'>{{ExamplesFront}}</div>", "afmt": VOCAB_BACK}])
VOCAB_LISTEN_MODEL = genanki.Model(1607392432, "Drama Vocab Listening (Multi-Example)", fields=VOCAB_FIELDS, css=VOCAB_CSS,
    templates=[{"name": "Listening", "qfmt": "{{Audio}}<div style='font-size:50px'>&#128266;</div><div class='listen-count'>{{Source}}</div>", "afmt": VOCAB_BACK}])


def format_word_fields(card, title, *, sounds=None):
    """Format one multi-example word card dict into Anki note fields."""
    target, examples = card["target"], card["examples"]
    sounds = [""] * len(examples) if sounds is None else sounds
    front, back = [], []
    for ex, sound in zip(examples, sounds):
        marked = highlight_target(mark_names(ex), target)
        front.append(f"<div class='ex-front'>{marked}</div>")
        audio_span = f"<span class='ex-audio'>{sound}</span>" if sound else ""
        ts = f" · @{format_timestamp(ex['start'], compact=True)}" if "start" in ex else ""
        back.append(
            f"<div class='ex-block'><div class='ex-hanzi'>{audio_span}{marked}</div>"
            f"<div class='ex-pinyin'>{html.escape(ex['pinyin'])}</div><div class='ex-english'>{html.escape(ex['english'])}</div>"
            f"{grammar_html(ex.get('grammar'))}<details class='bd'><summary>Breakdown{ts}</summary>"
            f"{breakdown_table(ex, target=target, include_grammar=False)}</details></div>"
        )
    lv = format_hsk_badge(card["target_level"], unknown_label="Non-HSK", zero_label="")
    note = (card.get("note") or "").strip()
    note_html = f"<div class='word-note'>{html.escape(note).replace(chr(10), '<br>')}</div>" if note else ""
    meta = (html.escape(card["target_pinyin"])
            + (f" · <span class='gloss'>{html.escape(card['target_gloss'])}</span>" if card.get("target_gloss") else "")
            + (f"<span class='lv'>({lv})</span>" if lv else "")
            + note_html)
    n_ex = len(examples)
    if card.get("source"):
        src = f"{html.escape(title)} · {html.escape(card['source'])} · {n_ex} example{'s' if n_ex != 1 else ''}"
    elif "rank" in card and "count" in card:
        src = f"{html.escape(title)} · #{card['rank']} {html.escape(target)} (×{card['count']}) · {n_ex} example{'s' if n_ex != 1 else ''}"
    else:
        src = f"{html.escape(title)} · {html.escape(target)} · {n_ex} example{'s' if n_ex != 1 else ''}"
    return [html.escape(target), meta, "".join(front), "".join(back), "".join(sounds), src]


def build_word_package(cards, *, slug, title, out_path, audio_dir=None, vid=None, speed=1.0, jobs=8):
    """Build one .apkg of multi-example word cards (Reading + optional Listening subdecks)."""
    slow = speed != 1.0
    deck_title = f"{title} {speed:g}x" if slow else title
    read_deck = genanki.Deck(deck_id(f"{deck_title}::Reading"), f"{deck_title}::Reading")
    listen_deck = genanki.Deck(deck_id(f"{deck_title}::Listening"), f"{deck_title}::Listening")
    audio_dir = Path(audio_dir) if audio_dir is not None else None
    audio_path = (audio_dir / "audio.mka") if audio_dir is not None else None
    has_audio = bool(audio_path and audio_path.exists())
    clip_prefix = vid or (audio_dir.name if audio_dir is not None else slug)
    clips, kept, total_exs = ClipQueue(speed), 0, 0

    for c in cards:
        if c.get("skip") or c.get("fail") or not c.get("examples"):
            continue
        target, exs = c["target"], c["examples"]
        sounds = [
            clips.add(audio_path, ex["start"], ex["end"],
                      audio_dir / "clips" / f"{clip_prefix}_{int(ex['start']*100):07d}_{int(ex['end']*100):07d}{clips.suffix}.mp3")
            if has_audio else "" for ex in exs
        ]
        fields = format_word_fields(c, title, sounds=sounds)
        tags = list(dict.fromkeys(
            [f"vocab::{slug}", f"level::{level_name(c['target_level'])}", f"word::{target}", f"examples::{len(exs)}", "rev::2"]
            + ["cleanup::typo_fixed"] * any(ex.get("typo_fixed") for ex in exs)
            + ["cleanup::grammar"] * any(ex.get("grammar") for ex in exs)
            + ([f"speed::{speed:g}x"] if slow else [])
            + list(c.get("tags") or ())
        ))
        sfx = f"_{speed:g}x" if slow else ""
        read_deck.add_note(genanki.Note(model=VOCAB_READ_MODEL, fields=fields,
                                        guid=guid_for("vocab_multi_read" + sfx, slug, target), tags=tags))
        if has_audio:
            listen_deck.add_note(genanki.Note(model=VOCAB_LISTEN_MODEL, fields=fields,
                                              guid=guid_for("vocab_multi_listen" + sfx, slug, target), tags=tags))
        kept, total_exs = kept + 1, total_exs + len(exs)

    clips.slice_all(jobs=jobs)
    out_path = write_apkg([read_deck, listen_deck] if has_audio else [read_deck], out_path, clips.media)
    listen_part = f" + {kept} Listening" if has_audio else ""
    print(f"wrote {out_path} ({kept} Reading{listen_part} word cards, {total_exs} total examples)")
    return out_path


# ---------------------------------------------------------------- Comparison card & mixed deck builder
COMPARE_CSS = VOCAB_CSS + """
.compare-items { display: flex; flex-wrap: wrap; justify-content: center; gap: 10px 14px;
                 max-width: 22em; margin: 4px auto 12px; }
.cmp-chip { font-size: 44px; font-weight: bold; line-height: 1.2; color: #1a1a1a;
            background: #f4f6f9; border: 1px solid #dde3ec; border-radius: 10px;
            padding: 6px 14px; }
.compare-note { margin: 8px auto 10px; max-width: 36em; font-size: 16px; line-height: 1.45;
                color: #333; background: #fff8dc; border-left: 3px solid #e0a800;
                border-radius: 4px; padding: 7px 11px; text-align: left; }
table.compare-table { margin: 10px auto 0; max-width: 36em; width: 100%; border-collapse: collapse;
                      font-size: 17px; text-align: left; }
table.compare-table td { border-bottom: 1px solid #ddd; padding: 7px 8px; vertical-align: baseline; }
table.compare-table tr:last-child td { border-bottom: none; }
table.compare-table td.cmp-hanzi { font-size: 28px; font-weight: bold; white-space: nowrap; color: #1a1a1a; }
table.compare-table td.cmp-pinyin { color: #3a6ea5; white-space: nowrap; font-size: 16px; }
table.compare-table td.cmp-cue { color: #666; font-size: 15px; white-space: nowrap; }
table.compare-table td.cmp-gloss { color: #222; font-size: 16px; }
.cmp-anchors { display: inline-block; margin-left: 6px; color: #3a6ea5; font-size: 15px; }
.cmp-lv { color: #888; font-size: 13px; margin-left: 4px; }

.nightMode .cmp-chip { color: #f5f5f5; background: #2a2d33; border-color: #3f4550; }
.nightMode .compare-note { color: #eee; background: #3a3216; border-left-color: #d4a017; }
.nightMode table.compare-table td { border-bottom-color: #3a3a3a; }
.nightMode table.compare-table td.cmp-hanzi { color: #f5f5f5; }
.nightMode table.compare-table td.cmp-pinyin { color: #7eb6ff; }
.nightMode table.compare-table td.cmp-cue { color: #aaa; }
.nightMode table.compare-table td.cmp-gloss { color: #e2e2e2; }
.nightMode .cmp-anchors { color: #7eb6ff; }
.nightMode .cmp-lv { color: #9a9a9a; }
"""

COMPARE_FIELDS = [{"name": n} for n in ("ItemsFront", "Summary", "ComparisonTable", "ExamplesBack", "Source")]
COMPARE_MODEL = genanki.Model(
    1607392441, "Vocab Comparison", fields=COMPARE_FIELDS, css=COMPARE_CSS,
    templates=[{
        "name": "Comparison",
        "qfmt": "<div class='compare-items'>{{ItemsFront}}</div>",
        "afmt": ("<div class='compare-items'>{{ItemsFront}}</div>{{Summary}}<hr id=answer>"
                 "{{ComparisonTable}}<div class='examples-back'>{{ExamplesBack}}</div>"
                 "<div class='source'>{{Source}}</div>"),
    }],
)


def format_comparison_fields(card, title):
    """Format one confusable-character/word comparison card into Anki note fields."""
    items = card["items"]
    front = "".join(f"<span class='cmp-chip'>{html.escape(it['text'])}</span>" for it in items)
    note = (card.get("note") or "").strip()
    summary = f"<div class='compare-note'>{html.escape(note).replace(chr(10), '<br>')}</div>" if note else ""

    has_cue = any((it.get("cue") or "").strip() for it in items)
    rows = []
    for it in items:
        cue_td = f"<td class='cmp-cue'>{html.escape((it.get('cue') or '').strip())}</td>" if has_cue else ""
        anchors = [a.strip() for a in (it.get("anchors") or ()) if a and a.strip()]
        anchor_html = f"<span class='cmp-anchors'>({html.escape('、'.join(anchors))})</span>" if anchors else ""
        lv_val = it.get("level", UNKNOWN)
        lv = format_hsk_badge(lv_val, unknown_label="", zero_label="")
        lv_html = f"<span class='cmp-lv'>{lv}</span>" if lv else ""
        rows.append(
            f"<tr><td class='cmp-hanzi'>{html.escape(it['text'])}</td>"
            f"<td class='cmp-pinyin'>{html.escape(it['pinyin'])}</td>"
            f"{cue_td}"
            f"<td class='cmp-gloss'>{html.escape(it['gloss'])}{anchor_html}{lv_html}</td></tr>"
        )
    table_html = "<table class='compare-table'>" + "".join(rows) + "</table>"

    all_targets = [it["text"] for it in items]
    ex_blocks = []
    for ex in card.get("examples") or ():
        ex_targets = [ex["target"]] if ex.get("target") else all_targets
        marked = highlight_targets(mark_names(ex), ex_targets)
        ex_blocks.append(
            f"<div class='ex-block'><div class='ex-hanzi'>{marked}</div>"
            f"<div class='ex-pinyin'>{html.escape(ex['pinyin'])}</div>"
            f"<div class='ex-english'>{html.escape(ex['english'])}</div>"
            f"{grammar_html(ex.get('grammar'))}<details class='bd'><summary>Breakdown</summary>"
            f"{breakdown_table(ex, target=ex.get('target'), include_grammar=False)}</details></div>"
        )

    n_items = len(items)
    src_parts = [html.escape(title)]
    if card.get("source"):
        src_parts.append(html.escape(card["source"]))
    src_parts.append(f"{n_items} items")
    return [front, summary, table_html, "".join(ex_blocks), " · ".join(src_parts)]


def build_mixed_package(cards, *, slug, title, out_path, deck_name=None, vocab_guid_slug=None):
    """Build one .apkg mixing vocab, sentence, and comparison Reading cards in a single deck."""
    full_deck_name = deck_name or title
    deck = genanki.Deck(deck_id(full_deck_name), full_deck_name)
    guid_slug = vocab_guid_slug or slug
    counts = Counter()

    for c in cards:
        if c.get("skip") or c.get("fail"):
            continue
        kind = c.get("kind") or "vocab"

        if kind == "vocab":
            if not c.get("examples"):
                continue
            target, exs = c["target"], c["examples"]
            fields = format_word_fields(c, title)
            tags = list(dict.fromkeys(
                [f"vocab::{slug}", "kind::vocab", f"level::{level_name(c['target_level'])}",
                 f"word::{target}", f"examples::{len(exs)}", "rev::2"]
                + ["cleanup::grammar"] * any(ex.get("grammar") for ex in exs)
                + list(c.get("tags") or ())
            ))
            deck.add_note(genanki.Note(
                model=VOCAB_READ_MODEL, fields=fields,
                guid=guid_for("vocab_multi_read", guid_slug, target), tags=tags,
            ))
            counts["vocab"] += 1

        elif kind == "sentence":
            source_parts = [html.escape(title)]
            if c.get("source"):
                source_parts.append(html.escape(c["source"]))
            source_line = " · ".join(source_parts)
            note = (c.get("note") or "").strip()
            note_html = f"<div class='word-note'>{html.escape(note).replace(chr(10), '<br>')}</div>" if note else ""
            fields = format_sentence_fields(c, source_line, include_audio=False)
            if note_html:
                fields[3] = note_html + fields[3]
            tags = list(dict.fromkeys(
                [f"misc::{slug}", "kind::sentence", f"level::{level_name(c['level'])}"]
                + (["cleanup::grammar"] if c.get("grammar") else [])
                + list(c.get("tags") or ())
            ))
            deck.add_note(genanki.Note(
                model=EBOOK_MODEL, fields=fields,
                guid=guid_for("misc_sentence_read", guid_slug, cjk(c["hanzi"])), tags=tags,
            ))
            counts["sentence"] += 1

        elif kind == "comparison":
            items = c.get("items") or []
            if len(items) < 2:
                continue
            fields = format_comparison_fields(c, title)
            cmp_key = "|".join(sorted(it["text"] for it in items))
            tags = list(dict.fromkeys(
                [f"misc::{slug}", "kind::comparison", f"items::{len(items)}"]
                + list(c.get("tags") or ())
            ))
            deck.add_note(genanki.Note(
                model=COMPARE_MODEL, fields=fields,
                guid=guid_for("misc_compare_read", guid_slug, cmp_key), tags=tags,
            ))
            counts["comparison"] += 1

        else:
            raise ValueError(f"Unknown card kind: {kind!r}")

    out_path = write_apkg([deck], out_path)
    total = sum(counts.values())
    print(f"wrote {out_path} ({counts['vocab']} vocab, {counts['sentence']} sentence, "
          f"{counts['comparison']} comparison; {total} total in {full_deck_name!r})")
    return out_path
