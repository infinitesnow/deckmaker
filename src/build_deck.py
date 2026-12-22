#!/usr/bin/env python3
"""Build Anki .apkg decks from finalized cards (videos/<source>/<id>/cards.json).

usage: build_deck.py VIDEO_DIR... [--source mc|peppa] [--out PATH] [--jobs N] [--no-slow]
"""
import argparse
from pathlib import Path

from decks import (
    LISTEN_MODEL, READ_MODEL, SentenceDeckBuilder, build_with_slow, format_band_counts,
    format_timestamp, format_video_source as format_source, guid_for, mark_names,
)
from dictionary import level_name
from paths import DECKS, cjk, deck_of, load_json, load_video_list

KIND_NAME = {"listen": "Listening", "read": "Reading"}
KIND_MODEL = {"listen": LISTEN_MODEL, "read": READ_MODEL}


def kinds_for(card, names_in_listening=False):
    return ["read", "listen"] if (names_in_listening or not card["has_name"]) and card.get("audio_ok", True) else ["read"]


def load_titles(source):
    """Map video_id -> title from DECKS[source]['list']."""
    return {vid: title for vid, title in load_video_list(source) if title}


def build_package(video_dirs, source, out_path, speed=1.0, jobs=8):
    cfg, titles, slow = DECKS[source], load_titles(source), speed != 1.0
    deck_name = f"{cfg['deck_name']} {speed:g}x" if slow else cfg["deck_name"]
    builder = SentenceDeckBuilder(speed=speed, sort_by_level=True, dedupe=True)
    deck_names = {k: f"{deck_name}::{KIND_NAME[k]}" for k in ("listen", "read")}
    for full in deck_names.values():
        builder.ensure_deck(full)

    for vdir in video_dirs:
        vid = vdir.name
        title = titles.get(vid) or load_json(vdir / "status.json").get("title") or vid
        for c in load_json(vdir / "cards.json", []):
            if c.get("skip") or c.get("fail"):
                continue
            key = cjk(c["hanzi"])
            audio_ok = c.get("audio_ok", True)
            clip = None
            if audio_ok:
                name = f"{vid}_{int(c['start'] * 100):07d}" + (f"_{int(c['end'] * 100):07d}" if c.get("merged") or c.get("split") else "")
                clip = (vdir / "audio.mka", c["start"], c["end"], vdir / "clips" / f"{name}{builder.clips.suffix}.mp3")
            source_line = format_source(cfg["deck_name"], vid, title, c)
            tags = (
                [f"{cfg['tag']}::{vid}", f"level::{level_name(c['level'])}"]
                + ["cleanup::merged"] * bool(c.get("merged")) + ["cleanup::split"] * bool(c.get("split"))
                + ["cleanup::english"] * bool(c.get("english_changed")) + ["cleanup::audio_fixed"] * bool(c.get("audio_fixed"))
                + ["cleanup::grammar"] * bool(c.get("grammar")) + ["cleanup::no_audio"] * (not audio_ok)
                + ([f"speed::{speed:g}x"] if slow else [])
            )
            for kind in kinds_for(c, cfg["names_in_listening"]):
                guid_kind = f"{kind}_{speed:g}x" if slow else kind
                guid = guid_for(guid_kind, key) if source == "mc" else guid_for(cfg["deck_name"], guid_kind, key)
                builder.add_card(deck_names[kind], c, model=KIND_MODEL[kind], guid=guid,
                                 source_line=source_line, tags=tags, clip=clip, include_audio=True, dedupe_key=key)

    builder.write(out_path, jobs=jobs)
    print(f"wrote {out_path}")
    for kind in ("listen", "read"):
        full = deck_names[kind]
        print(f"  {KIND_NAME[kind]}: {builder.count(full)} ({format_band_counts(builder.band_counts, full)})")


def build_all(video_dirs, source, out_path=None, jobs=8, include_slow=True):
    """Build normal 1.0x (and optionally 0.5x) decks for `video_dirs`."""
    build_with_slow(
        lambda path, speed: build_package(video_dirs, source, path, speed=speed, jobs=jobs),
        out_path or DECKS[source]["out"], include_slow=include_slow,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dirs", type=Path, nargs="+")
    ap.add_argument("--source", choices=DECKS, help="deck settings (default: inferred from folder)")
    ap.add_argument("--out", type=Path, help="override output .apkg path")
    ap.add_argument("--jobs", type=int, default=8, help="clips cut at once")
    ap.add_argument("--no-slow", action="store_true", help="skip building the 0.5x deck")
    args = ap.parse_args()
    source = args.source or deck_of(args.video_dirs[0])
    build_all(args.video_dirs, source, out_path=args.out, jobs=args.jobs, include_slow=not args.no_slow)


if __name__ == "__main__":
    main()
