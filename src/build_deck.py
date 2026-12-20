#!/usr/bin/env python3
"""Build Anki .apkg decks from finalized cards (videos/<source>/<id>/cards.json).

Deck settings (parent name, Listening/Reading bands, names-in-listening, output
path) come from paths.DECKS, inferred from the videos' folder (or --source).
Only cards that passed finalize.py (skip is None and fail is None) are included.
Each sentence appears at most once per kind (Listening / Reading) across all
videos. Sentence clips are sliced directly from the continuous audio.mka into
videos/<source>/<id>/clips/.

Builds two complete decks (Listening + Reading) per show unless --no-slow is set:
  <out>.apkg        normal 1.0x speed
  <out>_0.5x.apkg   0.5x speed (ffmpeg rubberband, pitch and formant preserved)

usage: build_deck.py VIDEO_DIR... [--source mc|peppa] [--out PATH] [--jobs N] [--no-slow]
"""
import argparse
import hashlib
import html
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import genanki

from dictionary import UNKNOWN, level_name, load_hsk
from paths import CJK_RE, DECKS, deck_of, load_json

PAD_BEFORE = 0.20
PAD_AFTER = 0.35

CSS = """
.card { font-family: "Noto Sans CJK SC", "PingFang SC", sans-serif;
        font-size: 22px; text-align: center; color: #222; background: #fff; }
.hanzi { font-size: 40px; line-height: 1.4; }
.pinyin { color: #3a6ea5; margin-top: 8px; }
.english { color: #444; margin-top: 8px; font-size: 20px; }
.name { color: #e07b00; }
.source { color: #999; font-size: 13px; margin-top: 14px; }
table.breakdown { margin: 14px auto 0; border-collapse: collapse; font-size: 17px; }
table.breakdown td { border-bottom: 1px solid #ddd; padding: 3px 10px; text-align: left; }
table.breakdown td.lv { color: #888; font-size: 14px; }
.grammar { margin: 12px auto 0; max-width: 34em; text-align: left; font-size: 17px;
           line-height: 1.45; color: #333; border-top: 1px solid #ddd; padding-top: 8px; }
.nightMode.card, .nightMode .card { color: #e8e8e8; background: #1e1e1e; }
.nightMode .pinyin { color: #7eb6ff; }
.nightMode .english { color: #d8d8d8; }
.nightMode .name { color: #ffab40; }
.nightMode .source { color: #9a9a9a; }
.nightMode table.breakdown td { border-bottom-color: #3a3a3a; }
.nightMode table.breakdown td.lv { color: #9a9a9a; }
.nightMode .grammar { color: #d8d8d8; border-top-color: #3a3a3a; }
"""
FIELDS = [{"name": n} for n in ("Hanzi", "Pinyin", "English", "Breakdown", "Audio", "Source")]
BACK = ("<div class='pinyin'>{{Pinyin}}</div><div class='english'>{{English}}</div>"
        "{{Breakdown}}<div class='source'>{{Source}}</div>")

LISTEN_MODEL = genanki.Model(
    1607392401, "Mandarin Corner Listening", fields=FIELDS, css=CSS,
    templates=[{"name": "Listening",
                "qfmt": "{{Audio}}<div style='font-size:50px'>&#128266;</div>",
                "afmt": "{{Audio}}<hr id=answer><div class='hanzi'>{{Hanzi}}</div>" + BACK}])
READ_MODEL = genanki.Model(
    1607392402, "Mandarin Corner Reading", fields=FIELDS, css=CSS,
    templates=[{"name": "Reading",
                "qfmt": "<div class='hanzi'>{{Hanzi}}</div>",
                "afmt": "<div class='hanzi'>{{Hanzi}}</div><hr id=answer>{{Audio}}" + BACK}])

KIND_NAME = {"listen": "Listening", "read": "Reading"}


def make_decks(name):
    decks = {}
    for kind in ("listen", "read"):
        full = f"{name}::{KIND_NAME[kind]}"
        deck_id = int(hashlib.sha1(full.encode()).hexdigest()[:12], 16)
        decks[kind] = genanki.Deck(deck_id, full)
    return decks


def kinds_for(card, names_in_listening=False):
    kinds = ["read"]
    if (names_in_listening or not card["has_name"]) and card.get("audio_ok", True):
        kinds.append("listen")
    return kinds


def slice_audio(audio, start, end, out, speed=1.0):
    if out.exists() and out.stat().st_size > 0:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp.mp3")
    # asetnsamples=1152 aligns rubberband's output frames for libmp3lame
    af = ["-af", f"rubberband=tempo={speed}:pitch=1.0:formant=preserved,asetnsamples=1152"] if speed != 1.0 else []
    subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(max(0, start - PAD_BEFORE)),
         "-to", str(end + PAD_AFTER), "-i", str(audio), "-vn", *af,
         "-codec:a", "libmp3lame", "-q:a", "4", str(tmp), "-y"], check=True)
    tmp.replace(out)


def mark_names(card):
    """hanzi with name words wrapped in span.name (single-pass, longest first)."""
    names = sorted({w["word"] for w in card["words"] if w["is_name"]}, key=len, reverse=True)
    escaped = html.escape(card["hanzi"])
    if not names:
        return escaped
    pat = re.compile("|".join(re.escape(html.escape(nm)) for nm in names))
    return pat.sub(lambda m: f"<span class='name'>{m.group(0)}</span>", escaped)


_HSK_LEVELS = None


def _exact_hsk(word):
    global _HSK_LEVELS
    if _HSK_LEVELS is None:
        _HSK_LEVELS = {w: info["level"] for w, info in load_hsk().items()}
    return _HSK_LEVELS.get(word, UNKNOWN)


def breakdown_table(card):
    rows, seen = [], set()
    for w in card["words"]:
        if w["word"] in seen:
            continue
        seen.add(w["word"])
        ex_lv = _exact_hsk(w["word"])
        if w["is_name"] and ex_lv == UNKNOWN:
            lv = "name"
        elif ex_lv == UNKNOWN or ex_lv <= 0:
            lv = "—"
        else:
            lv = f"HSK{'7-9' if ex_lv == 7 else ex_lv}"
        word = html.escape(w["word"])
        if w["is_name"]:
            word = f"<span class='name'>{word}</span>"
        rows.append(f"<tr><td>{word}</td><td>{html.escape(w['pinyin'])}</td>"
                    f"<td class='lv'>{lv}</td><td>{html.escape(w['gloss'])}</td></tr>")
    table = "<table class='breakdown'>" + "".join(rows) + "</table>"
    if card.get("grammar"):
        table += "<div class='grammar'>" + html.escape(card["grammar"]).replace("\n", "<br>") + "</div>"
    return table


def build_package(video_dirs, source, out_path, speed=1.0, jobs=8):
    cfg = DECKS[source]
    slow = speed != 1.0
    deck_name = f"{cfg['deck_name']} {speed:g}x" if slow else cfg["deck_name"]
    clip_suffix = f"_{str(speed).replace('.', '')}x" if slow else ""
    mc = source == "mc"
    decks = make_decks(deck_name)

    media, clips, seen = [], [], {"listen": set(), "read": set()}
    pending = {"listen": [], "read": []}
    band_counts = {}
    seq = 0
    for vdir in video_dirs:
        vid = vdir.name
        for c in load_json(vdir / "cards.json", []):
            if c.get("skip") or c.get("fail"):
                continue
            key = "".join(CJK_RE.findall(c["hanzi"]))
            targets = [k for k in kinds_for(c, cfg["names_in_listening"]) if key not in seen[k]]
            if not targets:
                continue
            sound = ""
            audio_ok = c.get("audio_ok", True)
            if audio_ok:
                name = f"{vid}_{int(c['start'] * 100):07d}"
                if c.get("merged") or c.get("split"):
                    name += f"_{int(c['end'] * 100):07d}"
                clip = vdir / "clips" / f"{name}{clip_suffix}.mp3"
                clips.append((vdir / "audio.mka", c["start"], c["end"], clip, speed))
                media.append(str(clip))
                sound = f"[sound:{clip.name}]"
            at = " ".join(f"@{float(k):.0f}s" for k, _, _ in c["sources"])
            source_line = f"{'MandarinCorner' if mc else cfg['deck_name']} {vid} {at}"
            if "hanzi_orig" in c:
                source_line += f"<br>Original: {html.escape(c['hanzi_orig'])}"
            fields = [mark_names(c), html.escape(c["pinyin"]), html.escape(c["english"]),
                      breakdown_table(c), sound, source_line]
            band = level_name(c["level"])
            card_tags = (
                ["cleanup::merged"] * bool(c.get("merged"))
                + ["cleanup::split"] * bool(c.get("split"))
                + ["cleanup::english"] * bool(c.get("english_changed"))
                + ["cleanup::audio_fixed"] * bool(c.get("audio_fixed"))
                + ["cleanup::grammar"] * bool(c.get("grammar"))
                + ["cleanup::no_audio"] * (not audio_ok)
                + ([f"speed::{speed:g}x"] if slow else [])
            )
            for kind in targets:
                seen[kind].add(key)
                model = LISTEN_MODEL if kind == "listen" else READ_MODEL
                guid_kind = f"{kind}_{speed:g}x" if slow else kind
                guid = (genanki.guid_for(guid_kind, key) if mc
                        else genanki.guid_for(cfg["deck_name"], guid_kind, key))
                note = genanki.Note(
                    model=model, fields=fields, guid=guid,
                    tags=[f"{cfg['tag']}::{vid}", f"level::{band}", *card_tags],
                )
                pending[kind].append((c["level"], seq, note))
                band_counts[(kind, band)] = band_counts.get((kind, band), 0) + 1
                seq += 1

    # Add notes ordered easiest -> hardest (preserving original video order within each level)
    for kind in ("listen", "read"):
        pending[kind].sort(key=lambda x: (x[0], x[1]))
        for _, _, note in pending[kind]:
            decks[kind].add_note(note)

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(lambda job: slice_audio(*job), clips))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pkg = genanki.Package(list(decks.values()))
    pkg.media_files = sorted(set(media))
    pkg.write_to_file(str(out_path))
    print(f"wrote {out_path}")
    for kind in ("listen", "read"):
        total = len(pending[kind])
        parts = ", ".join(f"{b}={band_counts.get((kind, b), 0)}" for b in ("HSK2", "HSK3", "HSK4", "HSK5", "HSK6", "HSK7-9"))
        print(f"  {KIND_NAME[kind]}: {total} ({parts})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dirs", type=Path, nargs="+")
    ap.add_argument("--source", choices=DECKS, help="deck settings (default: inferred from folder)")
    ap.add_argument("--out", type=Path, help="override output .apkg path")
    ap.add_argument("--jobs", type=int, default=8, help="clips cut at once")
    ap.add_argument("--no-slow", action="store_true", help="skip building the 0.5x deck")
    args = ap.parse_args()

    source = args.source or deck_of(args.video_dirs[0])
    out_path = args.out or DECKS[source]["out"]
    build_package(args.video_dirs, source, out_path, speed=1.0, jobs=args.jobs)
    if not args.no_slow:
        slow_out = out_path.with_name(f"{out_path.stem}_0.5x{out_path.suffix}")
        build_package(args.video_dirs, source, slow_out, speed=0.5, jobs=args.jobs)


if __name__ == "__main__":
    main()
