#!/usr/bin/env python3
"""End-to-end pipeline from raw videos to Anki decks.

Stages (all resumable; already-done videos and pass results are skipped):
  1. fetch      download + OCR (mc) or VTT captions (peppa) -> cues.json, audio.mka
  2. classify   filter cues + initial jieba/HSK/pinyin -> classified.json
  3. asr        local SenseVoice transcript per cue -> passes/asr.json
  4. cleanup    Claude Haiku 5.5 (Message Batches): merge/split, pinyin, English,
                CC-CEDICT entries, grammar flags, audio flags -> passes/cleanup.json
  5. finalize   deterministic fold + SenseVoice split times -> cards.json
  6. audio      Gemini Flash on flagged cards + Haiku recheck -> passes/audio_check.json
  7. grammar    Claude Sonnet 5.5 (Message Batches) -> passes/grammar.json
  8. build      slice clips + package .apkg + write reports in out/reports/

usage:
  run.py [--source mc|peppa] [--jobs N] [--threads T]
         [--from STAGE] [--build-only] [--no-llm]
"""
import argparse
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from paths import DECKS, DECKS_DIR, LOGS, REPORTS, ROOT, load_json, video_dir  # noqa: E402

PY = ROOT / ".venv" / "bin" / "python"
LOW_CUES_PER_MIN = 3
STAGES = ("fetch", "classify", "asr", "cleanup", "audio", "grammar", "build")


def videos(source):
    """-> [(id, title)] from the deck's video list ('id  # duration | title')."""
    out = []
    for line in DECKS[source]["list"].read_text(encoding="utf-8").splitlines():
        vid, _, comment = line.partition("#")
        if vid.strip():
            out.append((vid.strip(), comment.split("|", 1)[-1].strip()))
    return out


def status(vid, source):
    p = video_dir(vid, source) / "status.json"
    return load_json(p) if p.exists() else {"id": vid, "state": "pending"}


def fetch_one(vid, source, threads):
    # '--': YouTube IDs may start with '-'
    r = subprocess.run(
        [str(PY), str(ROOT / "src" / DECKS[source]["fetch"]),
         "--threads", str(threads), "--", vid],
        capture_output=True, text=True,
    )
    if r.returncode:
        return {"id": vid, "state": "error", "error": r.stderr[-500:]}
    return status(vid, source)


def write_reports(items, source, done_dirs):
    cfg = DECKS[source]
    rows = [status(vid, source) | {"title": title} for vid, title in items]
    cols = ["id", "state", "format", "cues", "cues_per_min", "detections", "seconds", "error", "title"]
    lines = ["\t".join(cols)] + ["\t".join(str(r.get(c, "")) for c in cols) for r in rows]
    cfg["report"].write_text("\n".join(lines) + "\n", encoding="utf-8")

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

    # Deck card summary from cards.json
    stats = Counter()
    fail_reasons = Counter()
    for vdir in done_dirs:
        for c in load_json(vdir / "cards.json", []):
            if c.get("skip"):
                stats["skipped"] += 1
                continue
            if c.get("fail"):
                stats["failed"] += 1
                for part in c["fail"].split("; "):
                    fail_reasons[part.split(":")[0].split("(")[0].strip()] += 1
                continue
            stats["kept"] += 1
            for k in ("merged", "split", "english_changed", "audio_fixed", "grammar"):
                if c.get(k):
                    stats[k] += 1
            if not c.get("audio_ok", True):
                stats["no_audio"] += 1

    md = [
        f"# {cfg['deck_name']} pipeline summary", "",
        "| Metric | Cards |", "|---|---|",
        f"| Kept (passed all checks) | {stats['kept']} |",
        f"| Failed (dropped) | {stats['failed']} |",
        f"| Skipped (nothing to learn) | {stats['skipped']} |",
        f"| Merged | {stats['merged']} |",
        f"| Split | {stats['split']} |",
        f"| English rewritten | {stats['english_changed']} |",
        f"| Fixed by audio check | {stats['audio_fixed']} |",
        f"| With grammar note | {stats['grammar']} |",
        f"| No audio (mismatch) | {stats['no_audio']} |",
    ]
    if fail_reasons:
        md += ["", "## Failure reasons", "", "| Reason | Cards |", "|---|---|"]
        md += [f"| {r} | {n} |" for r, n in fail_reasons.most_common()]
    cfg["summary"].write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"== summary: {cfg['summary']} (kept={stats['kept']}, failed={stats['failed']})")


def run_step(script, dirs, *extra, quiet=False):
    subprocess.run(
        [str(PY), str(ROOT / "src" / script), *map(str, dirs), *map(str, extra)],
        check=True,
        stdout=subprocess.DEVNULL if quiet else None,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=DECKS, default="mc")
    ap.add_argument("--jobs", type=int, default=4, help="parallel video downloads / finalize workers")
    ap.add_argument("--threads", type=int, default=2, help="OCR threads per video")
    ap.add_argument("--from", dest="start_at", choices=STAGES, default="fetch",
                    help="start pipeline at this stage")
    ap.add_argument("--build-only", action="store_true", help="shorthand for --from build")
    ap.add_argument("--no-llm", action="store_true", help="stop after fetch, classify, and asr")
    args = ap.parse_args()

    for d in (DECKS_DIR, REPORTS, LOGS):
        d.mkdir(parents=True, exist_ok=True)
    source = args.source
    start_idx = STAGES.index("build" if args.build_only else args.start_at)
    items = videos(source)

    if start_idx <= STAGES.index("fetch"):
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

    if start_idx <= STAGES.index("classify"):
        print("== classify", flush=True)
        run_step("classify.py", done, quiet=True)

    if start_idx <= STAGES.index("asr"):
        print("== asr", flush=True)
        run_step("asr.py", done, "--threads", str(args.jobs * args.threads))

    if not args.no_llm:
        if start_idx <= STAGES.index("cleanup"):
            print("== cleanup (Claude Haiku 5.5)", flush=True)
            run_step("cleanup.py", done)
            print("== finalize (after cleanup)", flush=True)
            run_step("finalize.py", done, "--jobs", str(args.jobs), quiet=True)

        if start_idx <= STAGES.index("audio"):
            print("== audio check (Gemini Flash + Haiku recheck)", flush=True)
            run_step("audio_check.py", done)
            print("== finalize (after audio)", flush=True)
            run_step("finalize.py", done, "--jobs", str(args.jobs), quiet=True)

        if start_idx <= STAGES.index("grammar"):
            print("== grammar (Claude Sonnet 5.5)", flush=True)
            run_step("grammar.py", done)

        print("== finalize", flush=True)
        run_step("finalize.py", done, "--jobs", str(args.jobs), quiet=True)
        print("== build deck", flush=True)
        run_step("build_deck.py", done, "--source", source)

    write_reports(items, source, done)


if __name__ == "__main__":
    sys.exit(main())
