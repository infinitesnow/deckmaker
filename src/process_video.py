#!/usr/bin/env python3
"""Process one YouTube video end to end into videos/<id>/:
  1. sample frames straight from the stream (no download) and pick the format
  2. download the video (temporary)
  3. extract cues -> cues.json
  4. keep the audio track -> audio.mka (sentence clips are cut from it later)
  5. delete the video
The outcome is recorded in status.json; a video whose status is 'done' or
'no_format' is skipped on later runs (delete status.json to redo it). A
sample frame is kept as sample.jpg, to help add formats for unknown layouts.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_cues import extract  # noqa: E402
from formats import select_format, spread_order  # noqa: E402
from ocr import make_ocr  # noqa: E402
from paths import video_dir

ROOT = Path(__file__).resolve().parent.parent
YTDLP = Path.home() / "yt-dlp" / "yt-dlp.sh"
VIDEO_FMT = "bv*[height<=720]"
N_SAMPLES = 24


def stream_info(vid):
    """-> (duration seconds, direct URL of the 720p video stream)"""
    out = subprocess.run(
        [str(YTDLP), "-f", VIDEO_FMT, "--print", "%(duration)s", "--print", "%(url)s",
         f"https://www.youtube.com/watch?v={vid}"],
        check=True, capture_output=True, text=True).stdout.split("\n")
    return float(out[0]), out[1]


def grab_frame(url, t, tries=2):
    for _ in range(tries):
        png = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{t:.1f}", "-i", url, "-frames:v", "1",
             "-f", "image2pipe", "-vcodec", "png", "-"],
            capture_output=True, timeout=120).stdout
        if png:
            return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        time.sleep(5)
    return None


def process(vid, threads):
    vdir = video_dir(vid, "mc")
    vdir.mkdir(parents=True, exist_ok=True)
    status_path = vdir / "status.json"
    if status_path.exists() and json.loads(status_path.read_text())["state"] in ("done", "no_format"):
        return
    status = {"id": vid}
    t0 = time.time()
    try:
        ocr = make_ocr(threads)
        duration, url = stream_info(vid)
        status["duration"] = duration
        times = np.linspace(duration * 0.05, duration * 0.95, N_SAMPLES)

        got = []

        def frames():
            for i in spread_order(N_SAMPLES):
                f = grab_frame(url, times[i])
                if f is not None:
                    got.append(i)
                    if not (vdir / "sample.jpg").exists():
                        cv2.imwrite(str(vdir / "sample.jpg"), f)
                yield f
        fmt, hits = select_format(frames(), ocr)
        status["detections"] = hits
        if fmt is None and len(got) < N_SAMPLES * 0.75:
            raise RuntimeError(f"only {len(got)} of {N_SAMPLES} sample frames downloaded")
        if fmt is None:
            status["state"] = "no_format"
            return
        status["format"] = fmt.name

        video = vdir / "video.mkv"
        subprocess.run(
            [str(YTDLP), "-f", f"{VIDEO_FMT}+ba/b[height<=720]", "--merge-output-format",
             "mkv", "-o", str(video), f"https://www.youtube.com/watch?v={vid}"],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        cues = extract(video, fmt, ocr)
        (vdir / "cues.json").write_text(json.dumps(cues, ensure_ascii=False, indent=1))
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-c:a", "copy",
                        str(vdir / "audio.mka"), "-y"], check=True)
        video.unlink()
        status.update(state="done", cues=len(cues),
                      cues_per_min=round(len(cues) / duration * 60, 1))
    except Exception as e:  # recorded and retried on the next run
        status.update(state="error", error=f"{type(e).__name__}: {e}"[:500])
    finally:
        status["seconds"] = round(time.time() - t0)
        status_path.write_text(json.dumps(status, indent=1))
        print(json.dumps(status), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    for vid in args.ids:
        process(vid, args.threads)
