"""Where things live (README: Layout).

  videos/<source>/<id>/      one folder per video; source = mc | peppa
      audio.mka, status.json, sample.jpg, subs/    what was downloaded
      cues.json -> classified.json -> cards.json    the stages
      passes/   results of the checking passes: asr, review, cleanup,
                audio_check, grammar, split_times (.json)
      clips/    deck clips (clips/check/: clips sent to the audio pass)
  out/decks/    .apkg files
  out/reports/  per-run reports (report.tsv, *_report.md)
  out/logs/     run logs
  out/state/    resume files of submitted batches
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESOURCES = ROOT / "resources"
VIDEOS = ROOT / "videos"
OUT = ROOT / "out"
DECKS = OUT / "decks"
REPORTS = OUT / "reports"
LOGS = OUT / "logs"
STATE = OUT / "state"
SOURCES = ("mc", "peppa")
# what differs per deck, found from a video's folder (videos/<source>/<id>):
# captions = typed captions (Peppa), not OCR'd burned-in subtitles; names = name<TAB>gloss file
DECK = {"mc": {"captions": False, "names": None},
        "peppa": {"captions": True, "names": RESOURCES / "peppa_names.tsv"}}


def deck_of(vdir):
    """"mc" | "peppa", from the video's folder (mc for one elsewhere)."""
    name = Path(vdir).resolve().parent.name
    return name if name in DECK else "mc"


def video_dir(vid, source=None):
    """videos/<source>/<id>; without a source, wherever the video is (mc if new)."""
    if source:
        return VIDEOS / source / vid
    for s in SOURCES:
        if (VIDEOS / s / vid).exists():
            return VIDEOS / s / vid
    return VIDEOS / "mc" / vid


def pass_path(vdir, name):
    """videos/<source>/<id>/passes/<name> (the folder is created when missing)."""
    d = Path(vdir) / "passes"
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def state_path(name):
    STATE.mkdir(parents=True, exist_ok=True)
    return STATE / name
