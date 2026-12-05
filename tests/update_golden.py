#!/usr/bin/env python3
"""Regenerate tests/data/clips/*/expected_cues.json and print what changed.
Run after an intended change in extraction, then review the diff."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from extract_cues import extract  # noqa: E402
from formats import BY_NAME  # noqa: E402
from ocr import make_ocr  # noqa: E402

ocr = make_ocr(8)
for clip in sorted(p for p in (ROOT / "tests" / "data" / "clips").iterdir() if p.is_dir()):
    path = clip / "expected_cues.json"
    old = json.loads(path.read_text()) if path.exists() else []
    new = extract(clip / "video.mkv", BY_NAME["bottom_band"], ocr)
    path.write_text(json.dumps(new, ensure_ascii=False, indent=1))
    gone = [c["hanzi"] for c in old if c not in new]
    added = [c["hanzi"] for c in new if c not in old]
    print(f"{clip.name}: {len(old)} -> {len(new)} cues")
    for h in gone:
        print(f"   - {h}")
    for h in added:
        print(f"   + {h}")
