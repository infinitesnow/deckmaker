#!/usr/bin/env python3
"""Process every video in resources/videos.txt, then build the deck.

Each video goes through src/process_video.py (detect format, download,
extract cues, keep audio, delete video); N run at once. Videos already done or
in no known format are skipped; errors are retried on the next run. Ends with
classify -> asr -> review -> classify -> build_deck, and reports in
out/report.tsv and out/review_report.md. The review needs an API key in
resources/api-key.txt; transcripts and verdicts are kept, so only new cards
are reviewed on later runs.

--source peppa builds the Peppa Pig deck instead: videos from
resources/peppa.txt, cues from their typed captions (captions.py), character
names from resources/peppa_names.tsv; one Listening and one Reading deck in
out/peppa_pig.apkg.

usage: run.py [--source mc|peppa] [--jobs N] [--threads T] [--build-only] [--no-review]
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from paths import DECKS, LOGS, REPORTS, video_dir  # noqa: E402

ROOT = Path(__file__).resolve().parent
PY = ROOT / ".venv" / "bin" / "python"
LOW_CUES_PER_MIN = 3   # below this a 'done' video is flagged for a look
RES = ROOT / "resources"
SOURCES = {
    "mc": {"list": "videos.txt", "fetch": "process_video.py", "classify": [], "review": [],
           "build": [], "review_report": "review_report.md", "report": "report.tsv"},
    "peppa": {"list": "peppa.txt", "fetch": "captions.py",
              "classify": ["--names", RES / "peppa_names.tsv", "--caption-pinyin"], "review": ["--captions"],
              "build": ["--deck", "Peppa Pig", "--merge-34", "--names-in-listening",
                        "--out", DECKS / "peppa_pig.apkg"],
              "review_report": "peppa_review_report.md", "report": "peppa_report.tsv"},
}
SRC, SOURCE = SOURCES["mc"], "mc"


def videos():
    """-> [(id, title)] from resources/videos.txt ('id  # duration | title')."""
    out = []
    for line in (RES / SRC["list"]).read_text().splitlines():
        vid, _, comment = line.partition("#")
        if vid.strip():
            out.append((vid.strip(), comment.split("|", 1)[-1].strip()))
    return out


def status(vid):
    p = video_dir(vid, SOURCE) / "status.json"
    return json.loads(p.read_text()) if p.exists() else {"id": vid, "state": "pending"}


def process(vid, threads):
    # '--': video ids may start with '-'
    r = subprocess.run([str(PY), str(ROOT / "src" / SRC["fetch"]),
                        "--threads", str(threads), "--", vid], capture_output=True, text=True)
    if r.returncode:
        return {"id": vid, "state": "error", "error": r.stderr[-500:]}
    return status(vid)


def report(items):
    rows = [status(vid) | {"title": title} for vid, title in items]
    cols = ["id", "state", "format", "cues", "cues_per_min", "detections", "seconds", "error", "title"]
    lines = ["\t".join(cols)] + ["\t".join(str(r.get(c, "")) for c in cols) for r in rows]
    (REPORTS / SRC["report"]).write_text("\n".join(lines) + "\n")
    by_state = {}
    for r in rows:
        by_state.setdefault(r["state"], []).append(r)
    print(f"== report: {REPORTS / SRC['report']}")
    for state, rs in sorted(by_state.items()):
        print(f"  {state}: {len(rs)}")
    low = [r for r in by_state.get("done", []) if r.get("cues_per_min", 0) < LOW_CUES_PER_MIN]
    for r in low:
        print(f"  low cue count: {r['id']} {r.get('cues_per_min')}/min  {r['title'][:60]}")
    for r in by_state.get("error", []):
        print(f"  error: {r['id']} {r.get('error', '')[:120]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=SOURCES, default="mc")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--no-review", dest="review", action="store_false",
                    help="skip the transcript check and Haiku review")
    args = ap.parse_args()
    global SRC, SOURCE
    SRC, SOURCE = SOURCES[args.source], args.source
    for d in (DECKS, REPORTS, LOGS):
        d.mkdir(parents=True, exist_ok=True)
    items = videos()

    if not args.build_only:
        todo = [vid for vid, _ in items if status(vid)["state"] not in ("done", "no_format")]
        print(f"== processing {len(todo)} of {len(items)} videos, {args.jobs} at a time", flush=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            futures = [pool.submit(process, vid, args.threads) for vid in todo]
            for i, f in enumerate(as_completed(futures), 1):
                s = f.result()
                print(f"[{i}/{len(todo)}] {s['id']} {s['state']} {s.get('format', '')} "
                      f"cues={s.get('cues', '')} {s.get('error', '')[:100]}", flush=True)

    done = [video_dir(vid, SOURCE) for vid, _ in items if status(vid)["state"] == "done"]
    if done:
        step = lambda name, *extra, quiet=False: subprocess.run(
            [str(PY), str(ROOT / "src" / name), *map(str, done), *extra], check=True,
            stdout=subprocess.DEVNULL if quiet else None)
        print("== classify", flush=True)
        step("classify.py", *SRC["classify"], quiet=True)
        if args.review and (ROOT / "resources" / "api-key.txt").exists():
            print("== transcribe clips", flush=True)
            step("asr.py", "--threads", str(args.jobs * args.threads))
            # review.py is deprecated for new videos: to be folded into cleanup.py
            # (see the TODO there), leaving one model pass per video
            print("== review (Claude Haiku, Message Batches)", flush=True)
            step("review.py", *SRC["review"])
            step("classify.py", *SRC["classify"], quiet=True)  # apply the review overlay
            step("review_report.py", "--out", REPORTS / SRC["review_report"])
        print("== build deck", flush=True)
        subprocess.run([str(PY), str(ROOT / "src" / "build_deck.py"), *map(str, done),
                        *map(str, SRC["build"])], check=True)
    report(items)


if __name__ == "__main__":
    sys.exit(main())
