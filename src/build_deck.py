#!/usr/bin/env python3
"""Build the Anki .apkg from classified cues of one or more videos.

A sentence's level is the HSK level of its hardest word (names excluded;
a word in no HSK list counts as 5+). Decks:
  Mandarin Corner::Listening::HSK2 / HSK3 / HSK4 / HSK5+
      front: audio; back: hanzi, pinyin, English, word breakdown.
      Sentences containing names or transliterations are left out: they are
      hard to recognise by ear.
  Mandarin Corner::Reading::HSK4 / HSK5+
      front: hanzi (names in orange); back: pinyin, English, breakdown, audio.
      HSK4 holds every sentence up to level 4.
Each sentence appears at most once per kind, across all videos.
Sentence clips are cut from videos/<id>/audio.mka into videos/<id>/clips/.

Other shows (e.g. --deck "Peppa Pig" --names-in-listening --merge-34):
sentences with names kept in Listening (a cartoon's few characters recur);
--merge-34 joins Listening HSK3 and HSK4 into one HSK3-4 deck (Peppa has few
HSK4 sentences); --single-level makes one Listening and one Reading deck.

Cards come from videos/<id>/cards.json (finalize.py: sentences joined or cut,
vetted dictionary entries, grammar notes) when it exists, else from
classified.json as before. A joined or cut card gets its own clip, one
continuous cut of audio.mka.
"""
import argparse
import hashlib
import html
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import genanki
from paths import DECKS

ROOT = Path(__file__).resolve().parent.parent
PAD_BEFORE = 0.20
PAD_AFTER = 0.35
UNKNOWN = 99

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

MC_DECK_IDS = {("listen", "HSK2"): 2059400201, ("listen", "HSK3"): 2059400202,
               ("listen", "HSK4"): 2059400203, ("listen", "HSK5+"): 2059400204,
               ("read", "HSK4"): 2059400211, ("read", "HSK5+"): 2059400212}
KIND_NAME = {"listen": "Listening", "read": "Reading"}


def make_decks(name, single_level, merge_34=False):
    """-> {(kind, band): Deck}; band is None with a single level."""
    keys = ([("listen", None), ("read", None)] if single_level else
            [("listen", "HSK2"), ("listen", "HSK3-4"), ("listen", "HSK5+"),
             ("read", "HSK4"), ("read", "HSK5+")] if merge_34 else list(MC_DECK_IDS))
    decks = {}
    for kind, band in keys:
        full = f"{name}::{KIND_NAME[kind]}" + (f"::{band}" if band else "")
        deck_id = (MC_DECK_IDS[(kind, band)] if name == "Mandarin Corner" and band else
                   int(hashlib.sha1(full.encode()).hexdigest()[:12], 16))
        decks[(kind, band)] = genanki.Deck(deck_id, full)
    return decks


def decks_for(cue, single_level=False, names_in_listening=False, merge_34=False):
    """-> deck keys this sentence goes into."""
    lv = cue["level"]
    band = "HSK2" if lv <= 2 else "HSK3" if lv == 3 else "HSK4" if lv == 4 else "HSK5+"
    if merge_34 and band in ("HSK3", "HSK4"):
        band = "HSK3-4"
    read_band = "HSK4" if lv <= 4 else "HSK5+"
    if single_level:
        band = read_band = None
    keys = [("read", read_band)]
    if (names_in_listening or not cue["has_name"]) and audio_ok(cue):
        keys.append(("listen", band))
    return keys


def audio_ok(cue):
    """False when review.py found the clip holds other speech (misaligned)."""
    return cue.get("review", {}).get("audio") != "mismatch"


def slice_audio(audio, start, end, out):
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(max(0, start - PAD_BEFORE)),
         "-to", str(end + PAD_AFTER), "-i", str(audio), "-vn",
         "-codec:a", "libmp3lame", "-q:a", "4", str(out), "-y"], check=True)


def mark_names(cue):
    """hanzi with name words wrapped in span.name (longest first)."""
    out = html.escape(cue["hanzi"])
    for nm in sorted({w["word"] for w in cue["words"] if w["is_name"]}, key=len, reverse=True):
        out = out.replace(html.escape(nm), f"<span class='name'>{html.escape(nm)}</span>")
    return out


def breakdown_table(cue):
    rows, seen = [], set()
    for w in cue["words"]:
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
    if cue.get("grammar"):
        table += "<div class='grammar'>" + html.escape(cue["grammar"]).replace("\n", "<br>") + "</div>"
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dirs", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=DECKS / "mandarin_corner.apkg")
    ap.add_argument("--jobs", type=int, default=8, help="clips cut at once")
    ap.add_argument("--deck", default="Mandarin Corner", help="parent deck name")
    ap.add_argument("--single-level", action="store_true", help="no HSK level subdecks")
    ap.add_argument("--names-in-listening", action="store_true",
                    help="keep sentences with names in the Listening deck")
    ap.add_argument("--merge-34", action="store_true", help="one Listening HSK3-4 deck")
    args = ap.parse_args()
    mc = args.deck == "Mandarin Corner"  # keep its card ids, tags and sources as they were
    tag = "mc" if mc else re.sub(r"\W+", "_", args.deck.lower())
    decks = make_decks(args.deck, args.single_level, args.merge_34)

    media, clips, seen = [], [], {"listen": set(), "read": set()}
    counts = {k: 0 for k in decks}
    for vdir in args.video_dirs:
        vid = vdir.name
        final = vdir / "cards.json"
        for c in json.loads((final if final.exists() else vdir / "classified.json").read_text()):
            if c["skip"] or c.get("fail"):  # fail: didn't check out at the end (finalize.py)
                continue
            key = "".join(re.findall(r"[一-鿿]", c["hanzi"]))
            targets = [d for d in decks_for(c, args.single_level, args.names_in_listening, args.merge_34)
                       if key not in seen[d[0]]]
            if not targets:
                continue
            sound = ""
            if audio_ok(c):
                name = f"{vid}_{int(c['start'] * 100):07d}"
                if c.get("merged") or c.get("split"):  # not the source card's clip
                    name += f"_{int(c['end'] * 100):07d}"
                clip = vdir / "clips" / f"{name}.mp3"
                clips.append((vdir / "audio.mka", c["start"], c["end"], clip))
                media.append(str(clip))
                sound = f"[sound:{clip.name}]"
            at = (" ".join(f"@{float(k):.0f}s" for k, _, _ in c["sources"]) if c.get("sources")
                  else f"@{int(c['start'])}s")
            source = f"{'MandarinCorner' if mc else args.deck} {vid} {at}"
            if "hanzi_ocr" in c:  # corrected in review: keep the OCR'd text visible
                source += f"<br>OCR: {html.escape(c['hanzi_ocr'])}"
            fields = [mark_names(c), html.escape(c["pinyin"]), html.escape(c["english"]),
                      breakdown_table(c), sound, source]
            review_tags = (["review::fixed"] * ("hanzi_ocr" in c) +
                           ["review::pinyin"] * ("pinyin_generated" in c) +
                           ["review::translated"] * bool(c.get("english_translated")) +
                           ["review::no_audio"] * (not audio_ok(c)) +
                           ["cleanup::merged"] * bool(c.get("merged")) +
                           ["cleanup::split"] * bool(c.get("split")) +
                           ["cleanup::english"] * bool(c.get("english_changed")) +
                           ["cleanup::audio_fixed"] * bool(c.get("audio_fixed")) +
                           ["cleanup::grammar"] * bool(c.get("grammar")))
            for kind, band in targets:
                seen[kind].add(key)
                model = LISTEN_MODEL if kind == "listen" else READ_MODEL
                guid = genanki.guid_for(kind, key) if mc else genanki.guid_for(args.deck, kind, key)
                level = band or ("HSK2" if c["level"] <= 2 else "HSK3" if c["level"] == 3 else
                                 "HSK4" if c["level"] == 4 else "HSK5+")
                decks[(kind, band)].add_note(genanki.Note(
                    model=model, fields=fields, guid=guid,
                    tags=[f"{tag}::{vid}", f"level::{level}", *review_tags]))
                counts[(kind, band)] += 1

    # cut the sentence clips, several ffmpeg processes at once (existing clips are kept)
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda job: slice_audio(*job), clips))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pkg = genanki.Package(list(decks.values()))
    pkg.media_files = sorted(set(media))
    pkg.write_to_file(str(args.out))
    print(f"wrote {args.out}")
    for (kind, band), n in counts.items():
        print(f"  {KIND_NAME[kind]} {band or ''}: {n}")


if __name__ == "__main__":
    main()
