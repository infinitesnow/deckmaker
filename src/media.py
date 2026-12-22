"""Shared YouTube, yt-dlp, ffmpeg, and ffprobe helpers used across video pipelines."""
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from paths import YTDLP

PAD_BEFORE = 0.20
PAD_AFTER = 0.35


def youtube_url(vid, seconds=None):
    """Build a YouTube watch URL with an optional integer-second timestamp."""
    sec = max(0, int(float(seconds))) if seconds is not None else 0
    return f"https://www.youtube.com/watch?v={vid}" + (f"&t={sec}s" if sec > 0 else "")


def parse_video_id(url_or_id):
    """Extract an 11-char YouTube video ID from a URL or bare ID."""
    s = url_or_id.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", s):
        return s
    for pat in (r"[?&]v=", r"youtu\.be/", r"/shorts/", r"/embed/"):
        if m := re.search(pat + r"([A-Za-z0-9_-]{11})", s):
            return m.group(1)
    raise ValueError(f"Cannot extract YouTube video ID from {url_or_id!r}")


def extract_audio(src, dst):
    """Copy audio stream from `src` into `dst` (e.g. audio.mka) atomically without re-encoding."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp{dst.suffix}")
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-vn", "-c:a", "copy", str(tmp), "-y"], check=True)
    tmp.replace(dst)


def download_video(vid, dst, *, fmt, extra_args=()):
    """Download video into `dst` (MKV) via yt-dlp if not already present."""
    dst = Path(dst)
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(YTDLP), "-f", fmt, *extra_args, "--merge-output-format", "mkv", "-o", str(dst), youtube_url(vid)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
    )
    return dst


def probe_duration(path):
    """Return media duration in seconds via ffprobe."""
    return float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True).stdout.strip())


def download_vtts(vid, subs_dir, langs, *, check=True):
    """Download VTT subtitle tracks for `vid` into `subs_dir` if none exist yet."""
    subs_dir = Path(subs_dir)
    subs_dir.mkdir(parents=True, exist_ok=True)
    if any(subs_dir.glob("*.vtt")):
        return
    subprocess.run(
        [str(YTDLP), "--skip-download", "--write-subs", "--write-auto-subs", "--sub-langs", ",".join(langs),
         "--sub-format", "vtt", "-o", str(subs_dir / "%(id)s.%(ext)s"), youtube_url(vid)],
        check=check, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def download_audio(vid, out_path, *, fmt="ba", extra_args=()):
    """Download best audio via yt-dlp and remux into `out_path` (e.g. audio.mka)."""
    out_path = Path(out_path)
    if out_path.exists():
        return
    tmp = out_path.with_name("audio.download")
    subprocess.run([str(YTDLP), "-f", fmt, *extra_args, "-o", str(tmp), youtube_url(vid)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    extract_audio(tmp, out_path)
    tmp.unlink(missing_ok=True)


def slice_audio(audio, start, end, out, speed=1.0):
    """Slice [start - PAD_BEFORE, end + PAD_AFTER] into an MP3 clip (optionally slowed)."""
    out = Path(out)
    if out.exists() and out.stat().st_size > 0:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp.mp3")
    # asetnsamples=1152 aligns rubberband's output frames for libmp3lame
    af = ["-af", f"rubberband=tempo={speed}:pitch=1.0:formant=preserved,asetnsamples=1152"] if speed != 1.0 else []
    subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(max(0, start - PAD_BEFORE)), "-to", str(end + PAD_AFTER),
         "-i", str(audio), "-vn", *af, "-codec:a", "libmp3lame", "-q:a", "4", str(tmp), "-y"], check=True)
    tmp.replace(out)


def slice_clips(clips, *, workers=8):
    """Slice (audio, start, end, out, speed) jobs in parallel, deduplicated by output path."""
    if clips:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(lambda job: slice_audio(*job), {job[3]: job for job in clips}.values()))
