"""Paths, deck settings, and small file helpers shared across the pipeline.

  videos/<source>/<id>/        one folder per video; source = mc | peppa
      audio.mka, status.json, sample.jpg, subs/    downloaded
      cues.json -> cards.json                      stages
      passes/   asr, cleanup, decision, audio_check, grammar, split_times (.json)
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


def cjk(s):
    """Extract only CJK characters from `s`."""
    return "".join(CJK_RE.findall(s))


# Single source of truth for per-deck settings (used by run.py, cleanup,
# audio_check, finalize, and build_deck).
DECKS = {
    "mc": {
        "list": RESOURCES / "videos.txt",
        "fetch": "process_video.py",
        "captions": False,
        "names": None,
        "deck_name": "Mandarin Corner",
        "tag": "mc",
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
    """State filename scoped by deck ('mc', 'peppa', or 'mc_peppa').
    Unclaimed results from subset runs stay in the state file (see llm.py)."""
    decks = "_".join(sorted({deck_of(v) for v in video_dirs}))
    return state_path(f"{prefix}_{decks}.json")


def cue_key(cue):
    return f"{cue['start']:.2f}"


def matches_keys(keys, only, name):
    """True when `only` is None or all `keys` belong to `only[name]`."""
    return only is None or set(keys) <= set(only.get(name, ()))


def load_video_list(source):
    """Parse DECKS[source]['list'] -> [(video_id, title), ...]."""
    list_path = DECKS[source]["list"]
    if not list_path.exists():
        return []
    out = []
    for line in list_path.read_text(encoding="utf-8").splitlines():
        vid, _, comment = line.partition("#")
        vid = vid.strip()
        if vid:
            out.append((vid, comment.split("|", 1)[-1].strip()))
    return out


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
