#!/usr/bin/env python3
"""End-to-end pipeline from raw videos to Anki decks.

Stages (all resumable):
  fetch          download + OCR (mc) or VTT captions (peppa) -> cues.json, audio.mka
  asr            local SenseVoice transcript per cue -> passes/asr.json
  cleanup        Claude Haiku 5.5 (Message Batches) -> passes/cleanup.json
  grade          Gemini Decision 2 card grading (audio,grammar,junk) + non-HSK words
                   granular sub-stages: grade-audio, grade-grammar, grade-junk, grade-hsk
  audio          Gemini Flash on flagged cards + Haiku recheck -> passes/audio_check.json
  grammar        Claude Sonnet 5.5 (Message Batches) -> passes/grammar.json
  build          finalize -> cards.json, slice clips, package .apkg + reports

usage:
  run.py [--source mc|peppa] [--jobs N] [--threads T]
         [--stages S1,S2,... | --from STAGE] [--build-only] [--no-llm] [--no-audio]
"""
import argparse
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import build_deck  # noqa: E402
import decision_grade  # noqa: E402
import finalize  # noqa: E402
from paths import DECKS, DECKS_DIR, LOGS, REPORTS, ROOT, load_json, load_video_list, video_dir  # noqa: E402

PY = ROOT / ".venv" / "bin" / "python"
LOW_CUES_PER_MIN = 3
STAGES = ("fetch", "asr", "cleanup", "grade", "audio", "grammar", "build")
GRADE_SUBSTAGES = ("grade-audio", "grade-grammar", "grade-junk", "grade-hsk")
VALID_STAGES = set(STAGES) | set(GRADE_SUBSTAGES)


def resolve_stages(*, stages_arg=None, start_at="fetch", build_only=False, no_llm=False, no_audio=False):
    """Resolve CLI stage flags into the set of active stage names."""
    if stages_arg:
        chosen = {s.strip() for s in stages_arg.split(",") if s.strip()}
        if bad := sorted(chosen - VALID_STAGES):
            raise ValueError(f"unknown stage(s) {bad}; valid: {', '.join((*STAGES, *GRADE_SUBSTAGES))}")
        if not chosen:
            raise ValueError("specify at least one stage")
    else:
        start_idx = STAGES.index("build" if build_only else start_at)
        chosen = set(STAGES[start_idx:])
        if no_llm:
            chosen &= {"fetch", "asr"}
        if no_audio:
            chosen.discard("audio")
    if "grade" in chosen:
        chosen.update(GRADE_SUBSTAGES)
    return chosen


def status(vid, source):
    p = video_dir(vid, source) / "status.json"
    return load_json(p) if p.exists() else {"id": vid, "state": "pending"}


def fetch_one(vid, source, threads):
    r = subprocess.run(
        [str(PY), str(ROOT / "src" / DECKS[source]["fetch"]), "--threads", str(threads), "--", vid],
        capture_output=True, text=True,
    )
    return {"id": vid, "state": "error", "error": r.stderr[-500:]} if r.returncode else status(vid, source)


def write_reports(items, source, done_dirs):
    cfg = DECKS[source]
    rows = [status(vid, source) | {"title": title} for vid, title in items]
    cols = ["id", "state", "format", "cues", "cues_per_min", "detections", "seconds", "error", "title"]
    cfg["report"].write_text(
        "\n".join(["\t".join(cols)] + ["\t".join(str(r.get(c, "")) for c in cols) for r in rows]) + "\n",
        encoding="utf-8",
    )
    by_state = {}
    for r in rows:
        by_state.setdefault(r["state"], []).append(r)
    print(f"== report: {cfg['report']}")
    for state, rs in sorted(by_state.items()):
        print(f"  {state}: {len(rs)}")
    for r in by_state.get("done", []):
        if r.get("cues_per_min", 0) < LOW_CUES_PER_MIN:
            print(f"  low cue count: {r['id']} {r.get('cues_per_min')}/min  {r['title'][:60]}")
    for r in by_state.get("error", []):
        print(f"  error: {r['id']} {r.get('error', '')[:120]}")

    stats, fail_reasons = Counter(), Counter()
    for vdir in done_dirs:
        for c in load_json(vdir / "cards.json", []):
            if c.get("skip"):
                stats["skipped"] += 1
            elif c.get("fail"):
                stats["failed"] += 1
                for part in c["fail"].split("; "):
                    fail_reasons[part.split(":")[0].split("(")[0].strip()] += 1
            else:
                stats["kept"] += 1
                for k in ("merged", "split", "english_changed", "audio_fixed", "grammar"):
                    if c.get(k):
                        stats[k] += 1
                if not c.get("audio_ok", True):
                    stats["no_audio"] += 1

    metrics = [
        ("Kept (passed all checks)", "kept"), ("Failed (dropped)", "failed"),
        ("Skipped (nothing to learn)", "skipped"), ("Merged", "merged"), ("Split", "split"),
        ("English rewritten", "english_changed"), ("Fixed by audio check", "audio_fixed"),
        ("With grammar note", "grammar"), ("No audio (mismatch)", "no_audio"),
    ]
    md = [f"# {cfg['deck_name']} pipeline summary", "", "| Metric | Cards |", "|---|---|",
          *(f"| {label} | {stats[k]} |" for label, k in metrics)]
    if fail_reasons:
        md += ["", "## Failure reasons", "", "| Reason | Cards |", "|---|---|",
               *(f"| {r} | {n} |" for r, n in fail_reasons.most_common())]
    cfg["summary"].write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"== summary: {cfg['summary']} (kept={stats['kept']}, failed={stats['failed']})")


def run_step(script, dirs, *extra, quiet=False):
    subprocess.run(
        [str(PY), str(ROOT / "src" / script), *map(str, dirs), *map(str, extra)],
        check=True, stdout=subprocess.DEVNULL if quiet else None,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=DECKS, default="mc")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--stages",
                    help="comma-separated stages to run explicitly (e.g. grade-grammar,grammar,build)")
    ap.add_argument("--from", dest="start_at", choices=STAGES, default="fetch")
    ap.add_argument("--build-only", action="store_true", help="shorthand for --stages build")
    ap.add_argument("--no-llm", action="store_true", help="stop after fetch and asr")
    ap.add_argument("--no-audio", action="store_true", help="skip Gemini audio_check (flagged cards stay dropped)")
    args = ap.parse_args()

    if args.stages and (args.build_only or args.no_llm or args.no_audio or args.start_at != "fetch"):
        ap.error("--stages cannot be combined with --from, --build-only, --no-llm, or --no-audio")

    for d in (DECKS_DIR, REPORTS, LOGS):
        d.mkdir(parents=True, exist_ok=True)
    source = args.source
    active = resolve_stages(
        stages_arg=args.stages, start_at=args.start_at,
        build_only=args.build_only, no_llm=args.no_llm, no_audio=args.no_audio,
    )
    items = load_video_list(source)

    if "fetch" in active:
        todo = [vid for vid, _ in items if status(vid, source)["state"] not in ("done", "no_format")]
        print(f"== fetch: {len(todo)} of {len(items)} videos ({args.jobs} at a time)", flush=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            futures = [pool.submit(fetch_one, vid, source, args.threads) for vid in todo]
            for i, f in enumerate(as_completed(futures), 1):
                s = f.result()
                print(f"[{i}/{len(todo)}] {s['id']} {s['state']} {s.get('format', '')} "
                      f"cues={s.get('cues', '')} {s.get('error', '')[:100]}", flush=True)

    done = [video_dir(vid, source) for vid, _ in items if status(vid, source)["state"] == "done"]
    if not done:
        write_reports(items, source, done)
        return

    if "asr" in active:
        print("== asr", flush=True)
        run_step("asr.py", done, "--threads", str(args.jobs * args.threads))

    if "cleanup" in active:
        print("== cleanup (Claude Haiku 5.5)", flush=True)
        run_step("cleanup.py", done)
        finalize.finalize_videos(done, jobs=args.jobs, quiet=True)

    grade_checks = tuple(c for c in decision_grade.ALL_CHECKS if f"grade-{c}" in active)
    if grade_checks or "grade-hsk" in active:
        parts = [*grade_checks, *(["non-hsk"] if "grade-hsk" in active else [])]
        print(f"== grade (Gemini Decision 2: {', '.join(parts)})", flush=True)
        if grade_checks:
            decision_grade.grade_dirs(done, checks=grade_checks, jobs=args.jobs)
        if "grade-hsk" in active:
            decision_grade.grade_non_hsk_words(done, jobs=args.jobs)
        finalize.finalize_videos(done, jobs=args.jobs, quiet=True)

    if "audio" in active:
        print("== audio check (Gemini Flash + Haiku recheck)", flush=True)
        run_step("audio_check.py", done)
        finalize.finalize_videos(done, jobs=args.jobs, quiet=True)

    if "grammar" in active:
        print("== grammar (Claude Sonnet 5.5)", flush=True)
        run_step("grammar.py", done)
        if "build" not in active:
            finalize.finalize_videos(done, jobs=args.jobs, quiet=True)

    if "build" in active:
        print("== finalize & build deck", flush=True)
        finalize.finalize_videos(done, jobs=args.jobs, quiet=True)
        build_deck.build_all(done, source, jobs=args.jobs)

    write_reports(items, source, done)


if __name__ == "__main__":
    sys.exit(main())
