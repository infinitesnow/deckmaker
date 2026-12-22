#!/usr/bin/env python3
"""Transcribe each cue's audio with a local Mandarin speech-recognition model
(SenseVoice via sherpa-onnx), as an independent check of the OCR'd hanzi.

For every usable cue, the clip the card will play (same padding as media.py)
is transcribed and stored in videos/<source>/<id>/passes/asr.json as
{"<start>": "<transcript>"}. Videos that already have passes/asr.json are skipped.

usage: asr.py VIDEO_DIR... [--threads N]
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dictionary import cue_skip_reason  # noqa: E402
from media import PAD_AFTER, PAD_BEFORE  # noqa: E402
from paths import RESOURCES, cue_key, load_json, pass_path, write_json  # noqa: E402

MODEL = RESOURCES / "models" / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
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


def transcribe_cues(audio_path, cues, rec, batch=32):
    """Transcribe a list of cues against `audio_path` -> {cue_key: transcript}."""
    audio, result = load_audio(audio_path), {}
    for i in range(0, len(cues), batch):
        chunk = cues[i:i + batch]
        streams = []
        for c in chunk:
            s = rec.create_stream()
            s.accept_waveform(RATE, audio[int(max(0, c["start"] - PAD_BEFORE) * RATE):int((c["end"] + PAD_AFTER) * RATE)])
            streams.append(s)
        rec.decode_streams(streams)
        result.update((cue_key(c), s.result.text.strip()) for c, s in zip(chunk, streams))
    return result


def transcribe_video(vdir, rec=None, *, cues=None, threads=4, batch=32, filter_cues=True):
    vdir = Path(vdir)
    out_path, audio_path = pass_path(vdir, "asr.json"), vdir / "audio.mka"
    if out_path.exists():
        return load_json(out_path)
    if not audio_path.exists():
        return {}
    cues = load_json(vdir / "cues.json", []) if cues is None else cues
    if filter_cues:
        cues = [c for c in cues if not cue_skip_reason(c)]
    result = transcribe_cues(audio_path, cues, rec or make_recognizer(threads), batch=batch)
    write_json(out_path, result, ensure_ascii=False, indent=1)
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
