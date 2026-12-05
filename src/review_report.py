#!/usr/bin/env python3
"""Summarise the review overlay into out/reports/review_report.md:
  verified   the reviewer found the text correct
  fixed      OCR errors corrected in review (before -> after, reason)
  dropped    sentences the reviewer could not trust
  pinyin     generated pinyin with readings corrected in review
  no audio   clips holding other speech: kept for Reading without audio,
             left out of Listening
Counts cards (kept cues), not deduplicated notes.

usage: review_report.py VIDEO_DIR... [--out PATH]
"""
import argparse
import json
from pathlib import Path
from paths import REPORTS

ROOT = Path(__file__).resolve().parent.parent


def main(dirs, path):
    groups = {"verified": [], "fixed": [], "dropped": [],
              "no_audio": [], "unchecked": [], "pinyin_fixed": []}
    for vdir in map(Path, dirs):
        for c in json.loads((vdir / "classified.json").read_text()):
            r = c.get("review")
            item = (vdir.name, c)
            if c["skip"] == "dropped in review":
                groups["dropped"].append(item)
                continue
            if c["skip"]:
                continue
            if "pinyin_generated" in c:
                groups["pinyin_fixed"].append(item)
            if r and r["audio"] == "mismatch":
                groups["no_audio"].append(item)
            if r and r["text"] == "fix":
                groups["fixed"].append(item)
            elif r:
                groups["verified"].append(item)
            else:  # no transcript, or not reviewed yet
                groups["unchecked"].append(item)

    n = {k: len(v) for k, v in groups.items()}
    total = n["verified"] + n["fixed"] + n["unchecked"]
    src = lambda vid, c: f"[{vid} @{int(c['start'])}s](https://youtu.be/{vid}?t={int(c['start'])})"
    out = ["# Card review", "",
           f"{total} cards kept, {n['dropped']} dropped in review.", "",
           "| Group | Cards |", "|---|---|",
           f"| Verified: the reviewer found the text correct | {n['verified']} |",
           f"| Fixed: OCR error corrected | {n['fixed']} |",
           f"| Dropped: text unreliable | {n['dropped']} |",
           f"| Not checked (no transcript, or review pending) | {n['unchecked']} |",
           f"| Pinyin reading corrected | {n['pinyin_fixed']} |",
           f"| Clip holds other speech: no audio, left out of Listening | {n['no_audio']} |", ""]
    out += ["## Fixed", "", "| OCR | Fixed | Why | Source |", "|---|---|---|---|"]
    out += [f"| {c['hanzi_ocr']} | {c['hanzi']} | {c['review']['reason']} | {src(v, c)} |"
            for v, c in groups["fixed"]]
    out += ["", "## Dropped", "", "| OCR | Why | Source |", "|---|---|---|"]
    out += [f"| {c['hanzi']} | {c['review']['reason']} | {src(v, c)} |" for v, c in groups["dropped"]]
    out += ["", "## Pinyin corrected", "", "| Sentence | Generated | Corrected | Why | Source |",
            "|---|---|---|---|---|"]
    out += [f"| {c['hanzi']} | {c['pinyin_generated']} | {c['pinyin']} | {c['review']['reason']} | {src(v, c)} |"
            for v, c in groups["pinyin_fixed"]]
    out += ["", "## Clip holds other speech", "", "| Sentence | Why | Source |", "|---|---|---|"]
    out += [f"| {c['hanzi']} | {c['review']['reason']} | {src(v, c)} |" for v, c in groups["no_audio"]]
    path.write_text("\n".join(s.replace("\n", " ") for s in out) + "\n")
    print(f"wrote {path}")
    for k, v in n.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dirs", nargs="+")
    ap.add_argument("--out", type=Path, default=REPORTS / "review_report.md")
    args = ap.parse_args()
    main(args.video_dirs, args.out)
