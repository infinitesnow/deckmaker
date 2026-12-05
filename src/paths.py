"""Paths, deck settings, and small file helpers shared across the pipeline.

  videos/<source>/<id>/        one folder per video; source = mc | peppa
      audio.mka, status.json, sample.jpg, subs/    downloaded
      cues.json -> classified.json -> cards.json   stages
      passes/   asr, cleanup, audio_check, grammar, split_times (.json)
      clips/    deck clips (clips/check/: clips sent to audio_check)
  out/decks/    .apkg files
  out/reports/  per-run reports (report.tsv, *_summary.md)
  out/logs/     run logs
  out/state/    resumable Claude Message Batch state
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESOURCES = ROOT / "resources"
VIDEOS = ROOT / "videos"
OUT = ROOT / "out"
DECKS_DIR = OUT / "decks"
REPORTS = OUT / "reports"
LOGS = OUT / "logs"
STATE = OUT / "state"
YTDLP = Path.home() / "yt-dlp" / "yt-dlp.sh"

CJK_RE = re.compile(r"[一-鿿]")

# Single source of truth for per-deck settings (used by run.py, classify,
# cleanup, audio_check, finalize, and build_deck).
DECKS = {
    "mc": {
        "list": RESOURCES / "videos.txt",
        "fetch": "process_video.py",
        "captions": False,
        "names": None,
        "deck_name": "Mandarin Corner",
        "tag": "mc",
        "merge_34": False,
        "names_in_listening": False,
        "out": DECKS_DIR / "mandarin_corner.apkg",
        "report": REPORTS / "report.tsv",
        "summary": REPORTS / "mc_summary.md",
    },
    "peppa": {
        "list": RESOURCES / "peppa.txt",
        "fetch": "captions.py",
        "captions": True,
        "names": RESOURCES / "peppa_names.tsv",
        "deck_name": "Peppa Pig",
        "tag": "peppa_pig",
        "merge_34": True,
        "names_in_listening": True,
        "out": DECKS_DIR / "peppa_pig.apkg",
        "report": REPORTS / "peppa_report.tsv",
        "summary": REPORTS / "peppa_summary.md",
    },
}
SOURCES = tuple(DECKS)


def deck_of(vdir):
    """"mc" | "peppa", from the video's folder (defaults to "mc")."""
    name = Path(vdir).resolve().parent.name
    return name if name in DECKS else "mc"


def video_dir(vid, source=None):
    """videos/<source>/<id>; without a source, wherever the video exists (mc if new)."""
    if source:
        return VIDEOS / source / vid
    for s in SOURCES:
        if (VIDEOS / s / vid).exists():
            return VIDEOS / s / vid
    return VIDEOS / "mc" / vid


def pass_path(vdir, name):
    """videos/<source>/<id>/passes/<name> (creates passes/ if missing)."""
    d = Path(vdir) / "passes"
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def state_path(name):
    STATE.mkdir(parents=True, exist_ok=True)
    return STATE / name


def batch_state_path(prefix, video_dirs):
    """State filename scoped to the exact set of videos (so a subset run never
    collects and discards a pending full-deck batch)."""
    import hashlib
    vids = sorted(Path(v).name for v in video_dirs)
    decks = "_".join(sorted({deck_of(v) for v in video_dirs}))
    h = hashlib.sha1(",".join(vids).encode()).hexdigest()[:8]
    return state_path(f"{prefix}_{decks}_{h}.json")


def cue_key(cue):
    return f"{cue['start']:.2f}"


def load_json(path, default=None):
    p = Path(path)
    if not p.exists():
        return {} if default is None else default
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(path, data, **kw):
    """Write JSON atomically via a temporary file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, **kw), encoding="utf-8")
    tmp.replace(p)
