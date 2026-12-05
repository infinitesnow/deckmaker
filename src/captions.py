#!/usr/bin/env python3
"""Make videos/<id>/cues.json from a video's caption tracks instead of OCR
(for channels that upload hand-written captions, e.g. the Peppa Pig playlist).

The hanzi, pinyin and English lines may sit in one track (three lines per cue)
or in separate tracks (zh-Hans, zh-SG, en-GB); YouTube lists some of them as
"automatic" although they are typed by the uploader. The hanzi track with the
most cues sets the timeline; each other line is taken from the cue that
overlaps it most. A missing pinyin or English line is left empty (classify
generates the pinyin, review.py translates). Also downloads the audio track
-> audio.mka; the video itself is never downloaded.

Writes cues.json in extract_cues.py's format ({start, end, hanzi, pinyin_ocr,
english, conf}) and status.json, like process_video.py.

usage: captions.py ID...
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from paths import video_dir

ROOT = Path(__file__).resolve().parent.parent
YTDLP = Path.home() / "yt-dlp" / "yt-dlp.sh"
LANGS = ["zh-Hans", "zh-CN", "zh", "zh-SG", "en-GB", "en"]
HANZI_TRACKS = ["zh-Hans", "zh-CN", "zh"]
PINYIN_TRACKS = ["zh-SG", "zh-CN", "zh"]
ENGLISH_TRACKS = ["en-GB", "en", "zh", "zh-CN"]
OFFSETS = ROOT / "resources" / "caption_offsets.tsv"  # id<TAB>seconds, for shifted uploads
MIN_OVERLAP = 0.5  # share of the hanzi cue's time another track's cue must cover

CJK_RE = re.compile(r"[一-鿿]")
TONE_RE = re.compile(r"[āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ]")
# some tracks write the third tone with a breve (ă); pinyin uses a caron (ǎ)
BREVE_TO_CARON = str.maketrans("ăĕĭŏŭĂĔĬŎŬ", "ǎěǐǒǔǍĚǏǑǓ")


def line_kind(line):
    if re.search(r"[:：].*[A-Za-z]", line) and CJK_RE.search(line):
        return None  # a vocabulary note ("尽全力：with all one's forces")
    if CJK_RE.search(line):
        return "hanzi"
    if TONE_RE.search(line):
        return "pinyin"
    if re.search(r"[A-Za-z]", line):
        return "english"
    return None


def seconds(ts):
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_vtt(path):
    """-> [{start, end, hanzi?, pinyin?, english?}] (first line of each kind)"""
    cues, cur = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        if "-->" in line:
            a, b = line.split("-->")
            cur = {"start": seconds(a.strip()), "end": seconds(b.split()[0])}
            cues.append(cur)
        elif cur is not None and line.strip():
            text = re.sub(r"<[^>]+>", "", line).strip().translate(BREVE_TO_CARON)
            kind = line_kind(text)
            if kind:
                cur.setdefault(kind, text)
    return cues


def best_match(cue, cues, kind):
    """The `kind` line of the cue in `cues` overlapping `cue` the most, or None."""
    best, best_ov = None, 0.0
    for c in cues:
        if kind not in c:
            continue
        ov = min(cue["end"], c["end"]) - max(cue["start"], c["start"])
        if ov > best_ov:
            best, best_ov = c[kind], ov
    span = max(cue["end"] - cue["start"], 1e-3)
    return best if best_ov / span >= MIN_OVERLAP else None


def merge(tracks):
    """tracks: {lang: [cue]} -> cues in extract_cues.py's format."""
    anchors = [lang for lang in HANZI_TRACKS if lang in tracks]
    if not anchors:
        return []
    anchor = max(anchors, key=lambda lang: sum("hanzi" in c for c in tracks[lang]))
    out = []
    for c in tracks[anchor]:
        if "hanzi" not in c:
            continue
        lines = {k: c[k] for k in ("pinyin", "english") if k in c}  # same cue first
        for kind, order in (("pinyin", PINYIN_TRACKS), ("english", ENGLISH_TRACKS)):
            for lang in order if kind not in lines else []:
                line = best_match(c, tracks[lang], kind) if lang in tracks else None
                if line:
                    lines[kind] = line
                    break
        out.append({"start": round(c["start"], 3), "end": round(c["end"], 3),
                    "hanzi": c["hanzi"], "pinyin_ocr": lines.get("pinyin", ""),
                    "english": lines.get("english", ""), "conf": 1.0})
    return out


def offset(vid):
    if OFFSETS.exists():
        for line in OFFSETS.read_text().splitlines():
            if line.split("\t")[0] == vid:
                return float(line.split("\t")[1])
    return 0.0


def download(vid, vdir):
    url = f"https://www.youtube.com/watch?v={vid}"
    subs = vdir / "subs"
    subs.mkdir(exist_ok=True)
    if not any(subs.glob("*.vtt")):  # kept: delete status.json to re-merge them
        subprocess.run([str(YTDLP), "--skip-download", "--write-subs", "--write-auto-subs",
                        "--sub-langs", ",".join(LANGS), "--sub-format", "vtt",
                        "-o", str(subs / "%(id)s.%(ext)s"), url],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tracks = {}
    for lang in LANGS:
        p = subs / f"{vid}.{lang}.vtt"
        if p.exists():
            tracks[lang] = parse_vtt(p)
    if not (vdir / "audio.mka").exists():
        tmp = vdir / "audio.download"
        subprocess.run([str(YTDLP), "-f", "ba", "-o", str(tmp), url], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(tmp), "-vn", "-c:a", "copy",
                        str(vdir / "audio.mka"), "-y"], check=True)
        tmp.unlink()
    duration = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
         str(vdir / "audio.mka")], check=True, capture_output=True, text=True).stdout)
    return tracks, duration


def process(vid):
    vdir = video_dir(vid, "peppa")
    vdir.mkdir(parents=True, exist_ok=True)
    status_path = vdir / "status.json"
    if status_path.exists() and json.loads(status_path.read_text())["state"] in ("done", "no_format"):
        return
    status, t0 = {"id": vid, "format": "captions"}, time.time()
    try:
        tracks, duration = download(vid, vdir)
        cues = merge(tracks)
        shift = offset(vid)
        for c in cues:
            c["start"], c["end"] = round(c["start"] + shift, 3), round(c["end"] + shift, 3)
        cues = [c for c in cues if c["start"] >= 0]
        status["duration"] = duration
        if not cues:
            status["state"] = "no_format"
            return
        (vdir / "cues.json").write_text(json.dumps(cues, ensure_ascii=False, indent=1))
        status.update(state="done", tracks=sorted(tracks), cues=len(cues),
                      cues_per_min=round(len(cues) / duration * 60, 1),
                      no_pinyin=sum(not c["pinyin_ocr"] for c in cues),
                      no_english=sum(not c["english"] for c in cues))
    except Exception as e:  # recorded and retried on the next run
        status.update(state="error", error=f"{type(e).__name__}: {e}"[:500])
    finally:
        status["seconds"] = round(time.time() - t0)
        status_path.write_text(json.dumps(status, indent=1))
        print(json.dumps(status), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--threads", type=int, help="ignored (same interface as process_video.py)")
    args = ap.parse_args()
    for vid in args.ids:
        process(vid)
    sys.exit(0)
