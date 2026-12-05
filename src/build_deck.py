#!/usr/bin/env python3
"""Build Anki .apkg decks from finalized cards (videos/<source>/<id>/cards.json).

Deck settings (parent name, Listening/Reading bands, names-in-listening, output
path) come from paths.DECKS, inferred from the videos' folder (or --source).
Only cards that passed finalize.py (skip is None and fail is None) are included.
Each sentence appears at most once per kind (Listening / Reading) across all
videos. Sentence clips are sliced directly from the continuous audio.mka into
videos/<source>/<id>/clips/.

Also builds a separate 0.5x-speed Listening deck (<out>_listening_0.5x.apkg)
using ffmpeg's rubberband filter (pitch and formant preserved), unless --no-slow
is passed.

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

from dictionary import UNKNOWN, level_name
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

MC_DECK_IDS = {
    ("listen", "HSK2"): 2059400201, ("listen", "HSK3"): 2059400202,
    ("listen", "HSK4"): 2059400203, ("listen", "HSK5+"): 2059400204,
    ("read", "HSK4"): 2059400211, ("read", "HSK5+"): 2059400212,
}
KIND_NAME = {"listen": "Listening", "listen_0.5x": "Listening 0.5x", "read": "Reading"}


def make_decks(name, merge_34=False, listen_kind="listen", include_read=True):
    listen_bands = ["HSK2", "HSK3-4", "HSK5+"] if merge_34 else ["HSK2", "HSK3", "HSK4", "HSK5+"]
    keys = [(listen_kind, b) for b in listen_bands]
    if include_read:
        keys += [("read", "HSK4"), ("read", "HSK5+")]
    decks = {}
    for kind, band in keys:
        full = f"{name}::{KIND_NAME[kind]}::{band}"
        deck_id = (MC_DECK_IDS[(kind, band)] if name == "Mandarin Corner" and (kind, band) in MC_DECK_IDS else
                   int(hashlib.sha1(full.encode()).hexdigest()[:12], 16))
        decks[(kind, band)] = genanki.Deck(deck_id, full)
    return decks


def decks_for(card, names_in_listening=False, merge_34=False):
    lv = card["level"]
    listen_band = level_name(lv, merge_34=merge_34)
    read_band = "HSK4" if lv <= 4 else "HSK5+"
    keys = [("read", read_band)]
    if (names_in_listening or not card["has_name"]) and card.get("audio_ok", True):
        keys.append(("listen", listen_band))
    return keys


def slice_audio(audio, start, end, out, speed=1.0):
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    af = ["-af", f"rubberband=tempo={speed}:pitch=1.0:formant=preserved"] if speed != 1.0 else []
    subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(max(0, start - PAD_BEFORE)),
         "-to", str(end + PAD_AFTER), "-i", str(audio), "-vn", *af,
         "-codec:a", "libmp3lame", "-q:a", "4", str(out), "-y"], check=True)


def mark_names(card):
    """hanzi with name words wrapped in span.name (single-pass, longest first)."""
    names = sorted({w["word"] for w in card["words"] if w["is_name"]}, key=len, reverse=True)
    escaped = html.escape(card["hanzi"])
    if not names:
        return escaped
    pat = re.compile("|".join(re.escape(html.escape(nm)) for nm in names))
    return pat.sub(lambda m: f"<span class='name'>{m.group(0)}</span>", escaped)


def breakdown_table(card):
    rows, seen = [], set()
    for w in card["words"]:
        if w["word"] in seen:
            continue
        seen.add(w["word"])
        lv = ("name" if w["is_name"] and w["level"] == 0 else "?" if w["level"] == UNKNOWN else
              "-" if w["level"] == 0 else f"HSK{'7-9' if w['level'] == 7 else w['level']}")
        word = html.escape(w["word"])
        if w["is_name"]:
            word = f"<span class='name'>{word}</span>"
        rows.append(f"<tr><td>{word}</td><td>{html.escape(w['pinyin'])}</td>"
                    f"<td class='lv'>{lv}</td><td>{html.escape(w['gloss'])}</td></tr>")
    table = "<table class='breakdown'>" + "".join(rows) + "</table>"
    if card.get("grammar"):
        table += "<div class='grammar'>" + html.escape(card["grammar"]).replace("\n", "<br>") + "</div>"
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dirs", type=Path, nargs="+")
    ap.add_argument("--source", choices=DECKS, help="deck settings (default: inferred from folder)")
    ap.add_argument("--out", type=Path, help="override output .apkg path")
    ap.add_argument("--jobs", type=int, default=8, help="clips cut at once")
    ap.add_argument("--no-slow", action="store_true", help="skip building the 0.5x Listening deck")
    args = ap.parse_args()

    source = args.source or deck_of(args.video_dirs[0])
    cfg = DECKS[source]
    out_path = args.out or cfg["out"]
    mc = source == "mc"
    decks = make_decks(cfg["deck_name"], cfg["merge_34"])
    slow_decks = None if args.no_slow else make_decks(
        cfg["deck_name"], cfg["merge_34"], listen_kind="listen_0.5x", include_read=False)

    media, slow_media, clips = [], [], []
    seen = {"listen": set(), "read": set()}
    counts = {k: 0 for k in decks}
    slow_counts = {k: 0 for k in (slow_decks or {})}

    for vdir in args.video_dirs:
        vid = vdir.name
        for c in load_json(vdir / "cards.json", []):
            if c.get("skip") or c.get("fail"):
                continue
            key = "".join(CJK_RE.findall(c["hanzi"]))
            targets = [d for d in decks_for(c, cfg["names_in_listening"], cfg["merge_34"])
                       if key not in seen[d[0]]]
            if not targets:
                continue
            sound = ""
            slow_sound = ""
            audio_ok = c.get("audio_ok", True)
            if audio_ok:
                name = f"{vid}_{int(c['start'] * 100):07d}"
                if c.get("merged") or c.get("split"):
                    name += f"_{int(c['end'] * 100):07d}"
                clip = vdir / "clips" / f"{name}.mp3"
                clips.append((vdir / "audio.mka", c["start"], c["end"], clip, 1.0))
                media.append(str(clip))
                sound = f"[sound:{clip.name}]"
                if slow_decks is not None and any(kind == "listen" for kind, _ in targets):
                    slow_clip = vdir / "clips" / f"{name}_05x.mp3"
                    clips.append((vdir / "audio.mka", c["start"], c["end"], slow_clip, 0.5))
                    slow_media.append(str(slow_clip))
                    slow_sound = f"[sound:{slow_clip.name}]"
            at = " ".join(f"@{float(k):.0f}s" for k, _, _ in c["sources"])
            source_line = f"{'MandarinCorner' if mc else cfg['deck_name']} {vid} {at}"
            if "hanzi_orig" in c:
                source_line += f"<br>Original: {html.escape(c['hanzi_orig'])}"
            hanzi_html = mark_names(c)
            py_html, en_html, br_html = html.escape(c["pinyin"]), html.escape(c["english"]), breakdown_table(c)
            fields = [hanzi_html, py_html, en_html, br_html, sound, source_line]
            card_tags = (
                ["cleanup::merged"] * bool(c.get("merged"))
                + ["cleanup::split"] * bool(c.get("split"))
                + ["cleanup::english"] * bool(c.get("english_changed"))
                + ["cleanup::audio_fixed"] * bool(c.get("audio_fixed"))
                + ["cleanup::grammar"] * bool(c.get("grammar"))
                + ["cleanup::no_audio"] * (not audio_ok)
            )
            for kind, band in targets:
                seen[kind].add(key)
                model = LISTEN_MODEL if kind == "listen" else READ_MODEL
                guid = (genanki.guid_for(kind, key) if mc
                        else genanki.guid_for(cfg["deck_name"], kind, key))
                tags = [f"{cfg['tag']}::{vid}", f"level::{band}", *card_tags]
                decks[(kind, band)].add_note(genanki.Note(
                    model=model, fields=fields, guid=guid, tags=tags))
                counts[(kind, band)] += 1
                if kind == "listen" and slow_decks is not None:
                    slow_guid = (genanki.guid_for("listen_0.5x", key) if mc
                                 else genanki.guid_for(cfg["deck_name"], "listen_0.5x", key))
                    slow_fields = [hanzi_html, py_html, en_html, br_html, slow_sound, source_line]
                    slow_decks[("listen_0.5x", band)].add_note(genanki.Note(
                        model=LISTEN_MODEL, fields=slow_fields, guid=slow_guid,
                        tags=[*tags, "speed::0.5x"]))
                    slow_counts[("listen_0.5x", band)] += 1

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda job: slice_audio(*job), clips))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pkg = genanki.Package(list(decks.values()))
    pkg.media_files = sorted(set(media))
    pkg.write_to_file(str(out_path))
    print(f"wrote {out_path}")
    for (kind, band), n in counts.items():
        print(f"  {KIND_NAME[kind]} {band}: {n}")

    if slow_decks is not None:
        slow_out = out_path.with_name(f"{out_path.stem}_listening_0.5x{out_path.suffix}")
        slow_pkg = genanki.Package(list(slow_decks.values()))
        slow_pkg.media_files = sorted(set(slow_media))
        slow_pkg.write_to_file(str(slow_out))
        print(f"wrote {slow_out}")
        for (kind, band), n in slow_counts.items():
            print(f"  {KIND_NAME[kind]} {band}: {n}")


if __name__ == "__main__":
    main()
