#!/usr/bin/env python3
"""Download binary test media (video clips & sample frames) listed in tests/data/sources.json.

Test media are excluded from git to avoid committing copyrighted video/images.
Run this script once on a fresh clone to enable the OCR & format-detection test suites:

  .venv/bin/python tests/fetch_data.py [--only clips|detect] [--force] [--check]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TESTDATA = ROOT / "tests" / "data"
sys.path.insert(0, str(ROOT / "src"))
from media import youtube_url  # noqa: E402
from paths import YTDLP  # noqa: E402
from process_video import N_SAMPLES, VIDEO_FMT, grab_frame, stream_info  # noqa: E402


def fetch_clip(rel, spec, force=False):
    out = TESTDATA / rel / "video.mkv"
    if out.exists() and not force:
        return "cached"
    out.parent.mkdir(parents=True, exist_ok=True)
    start, end = spec["start"], spec["start"] + spec["duration"]
    url = youtube_url(spec["id"])
    if out.exists():
        out.unlink()
    subprocess.run(
        [str(YTDLP), "-f", f"{VIDEO_FMT}+ba/b[height<=720]",
         "--download-sections", f"*{start:.1f}-{end:.1f}",
         "--force-keyframes-at-cuts", "--merge-output-format", "mkv",
         "-o", str(out), url],
        check=True,
    )
    return "fetched"


def fetch_detect(fmt, vid, force=False):
    out_dir = TESTDATA / "detect" / fmt / vid
    existing = sorted(out_dir.glob("*.jpg")) if out_dir.exists() else []
    if len(existing) >= N_SAMPLES and not force:
        return "cached"
    out_dir.mkdir(parents=True, exist_ok=True)
    duration, url = stream_info(vid)
    times = np.linspace(duration * 0.05, duration * 0.95, N_SAMPLES)
    for i, t in enumerate(times):
        dst = out_dir / f"{i:02d}.jpg"
        if dst.exists() and not force:
            continue
        frame = grab_frame(url, t)
        if frame is not None:
            cv2.imwrite(str(dst), frame)
    return "fetched"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", choices=("clips", "detect"), help="fetch only clips or only detect frames")
    ap.add_argument("--force", action="store_true", help="re-download even if files already exist")
    ap.add_argument("--check", action="store_true", help="report missing files without downloading")
    args = ap.parse_args()

    sources = json.loads((TESTDATA / "sources.json").read_text(encoding="utf-8"))
    missing = 0

    if args.only in (None, "clips"):
        for rel, spec in sources["clips"].items():
            out = TESTDATA / rel / "video.mkv"
            if args.check:
                if not out.exists():
                    print(f"missing: {out.relative_to(ROOT)}")
                    missing += 1
                continue
            status = fetch_clip(rel, spec, force=args.force)
            print(f"[{status:7s}] {rel}/video.mkv ({spec['id']} @{spec['start']}s)")

    if args.only in (None, "detect"):
        for fmt, vids in sources["detect"].items():
            for vid in vids:
                out_dir = TESTDATA / "detect" / fmt / vid
                if args.check:
                    n = len(list(out_dir.glob("*.jpg"))) if out_dir.exists() else 0
                    if n < N_SAMPLES:
                        print(f"missing: {out_dir.relative_to(ROOT)} ({n}/{N_SAMPLES} frames)")
                        missing += 1
                    continue
                status = fetch_detect(fmt, vid, force=args.force)
                print(f"[{status:7s}] detect/{fmt}/{vid} ({N_SAMPLES} frames)")

    if args.check:
        print(f"check: {missing} missing" if missing else "check: all test media present")
        sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
