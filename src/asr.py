#!/usr/bin/env python3
"""Transcribe each card's audio with a local Mandarin speech-recognition model
(SenseVoice via sherpa-onnx), as an independent check of the OCR'd hanzi.

For every cue kept by classify.py, the clip the card will play (same padding as
build_deck.py) is transcribed and stored in videos/<id>/asr.json as
{"<start>": "<transcript>"}. Videos that already have asr.json are skipped.

usage: asr.py VIDEO_DIR... [--threads N]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_deck import PAD_AFTER, PAD_BEFORE  # noqa: E402
from paths import pass_path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "resources" / "models" / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
RATE = 16000


def make_recognizer(threads=4):
    import sherpa_onnx
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(MODEL / "model.int8.onnx"), tokens=str(MODEL / "tokens.txt"),
        num_threads=threads, language="zh", use_itn=True)


def load_audio(path, start=None, end=None):
    """The track (or start..end seconds of it) as 16 kHz mono float32."""
    seek = ["-ss", f"{start:.3f}", "-to", f"{end:.3f}"] if start is not None else []
    pcm = subprocess.run(
        ["ffmpeg", "-v", "error", *seek, "-i", str(path), "-vn", "-ac", "1", "-ar", str(RATE),
         "-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(pcm, np.float32)


def key(cue):
    return f"{cue['start']:.2f}"


def transcribe_video(vdir, rec, batch=32):
    out_path = pass_path(vdir, "asr.json")
    if out_path.exists():
        return json.loads(out_path.read_text())
    cues = [c for c in json.loads((vdir / "classified.json").read_text()) if not c["skip"]]
    audio = load_audio(vdir / "audio.mka")
    result = {}
    for i in range(0, len(cues), batch):
        chunk = cues[i:i + batch]
        streams = []
        for c in chunk:
            a = int(max(0, c["start"] - PAD_BEFORE) * RATE)
            b = int((c["end"] + PAD_AFTER) * RATE)
            s = rec.create_stream()
            s.accept_waveform(RATE, audio[a:b])
            streams.append(s)
        rec.decode_streams(streams)
        for c, s in zip(chunk, streams):
            result[key(c)] = s.result.text.strip()
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dirs", type=Path, nargs="+")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    rec = make_recognizer(args.threads)
    for vdir in args.video_dirs:
        r = transcribe_video(vdir, rec)
        print(f"{vdir.name}: {len(r)} clips", flush=True)
