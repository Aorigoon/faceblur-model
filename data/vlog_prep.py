#!/usr/bin/env python3
"""Vlog test-set prep for the face-blur model (EVAL ONLY).

Downloads the first 5 minutes (720p, video-only) of 4 public street
walking-tour YouTube videos, then produces:
  clips/<slug>.mp4              45 s continuous clip (60-105 s), H.264 crf 18,
                                original fps/res — for tracking / flicker eval
  frames_sparse/<slug>_%04d.jpg 1 frame per 2 s over the 5-min segment
  frames_dense/<slug>_%04d.jpg  10 fps frames for the 2 dense clips
  manifest.json                 per-clip source URL/title/window/fps/counts
  stats.json                    measured totals

Rules: only intentionally-public videos; never private cameras; eval-only;
never redistributed. Videos are downloaded with yt-dlp (VM proxy needs
--no-check-certificates) and cut with ffmpeg (stream copy for the segment,
re-encode for the exact clip window).

Usage: python3 vlog_prep.py   (runs in ~/workspace/faceblur-model/data/)
"""
import json
import os
import subprocess
import sys
import time

YTDLP = os.path.expanduser("~/.local/bin/yt-dlp")
BASE = os.path.dirname(os.path.abspath(__file__))
STAGE = os.path.join(BASE, "_staging", "vlog")
OUT = os.path.join(BASE, "vlog-test")  # final dataset dir (upload this)

VIDEOS = [
    # slug, youtube id, dense frames?
    ("tokyo_shibuya", "TUBDzfl5Hrk", True),
    ("nyc_times_square", "u68EWmtKZw0", True),
    ("london_oxford", "hYs5BsEP2QQ", False),
    ("istanbul_istiklal", "Fd-JRUM8pCM", False),
]
SEG_SECONDS = 300          # download first 5 min of each video
CLIP_START = 60            # clip window inside the segment
CLIP_SECONDS = 45
SPARSE_FPS = "1/2"
DENSE_FPS = 10
JPEG_Q = 85


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ytdlp_meta(video_id):
    url = f"https://www.youtube.com/watch?v={video_id}"
    r = run([YTDLP, "--no-check-certificates", "--js-runtimes", "node",
             "--no-playlist", "--dump-json", url])
    if r.returncode != 0:
        raise SystemExit(f"yt-dlp metadata failed for {video_id}: "
                         f"{r.stderr[-400:]}")
    return json.loads(r.stdout)


def ytdlp_stream_url(video_id):
    url = f"https://www.youtube.com/watch?v={video_id}"
    r = run([YTDLP, "--no-check-certificates", "--js-runtimes", "node",
             "--no-playlist", "-g",
             "-f", "bestvideo[height<=720][vcodec^=avc]/bestvideo[height<=720]",
             url])
    if r.returncode != 0 or not r.stdout.strip():
        raise SystemExit(f"yt-dlp -g failed for {video_id}: {r.stderr[-400:]}")
    return r.stdout.strip().splitlines()[0]


def segment_ok(seg):
    """True only if the segment file exists AND parses with ~full duration.

    A VM reboot can leave a truncated mp4 (no moov atom) — size alone is
    not a valid resume check, so verify with ffprobe.
    """
    if not os.path.exists(seg) or os.path.getsize(seg) < 1_000_000:
        return False
    r = run(["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_format", seg])
    if r.returncode != 0:
        return False
    try:
        dur = float(json.loads(r.stdout)["format"].get("duration", 0))
    except (KeyError, ValueError):
        return False
    return dur >= SEG_SECONDS - 10


def ffprobe(path):
    r = run(["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_streams", "-show_format", path])
    if r.returncode != 0:
        raise SystemExit(f"ffprobe failed for {path}: {r.stderr[-300:]}")
    return json.loads(r.stdout)


def video_stream(info):
    for s in info["streams"]:
        if s["codec_type"] == "video":
            return s
    raise SystemExit("no video stream found")


def fps_of(stream):
    num, den = stream.get("r_frame_rate", "0/1").split("/")
    return int(num) / int(den) if int(den) else 0.0


def main():
    os.makedirs(STAGE, exist_ok=True)
    for sub in ("clips", "frames_sparse", "frames_dense"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)

    manifest = {"videos": [], "notes": (
        "Eval-only test set. Sources are intentionally-public YouTube walking "
        "tours; frames/clips are NOT redistributed beyond this private Kaggle "
        "dataset. Sparse frames: 1 per 2 s over the 5-min segment. Dense "
        "frames: 10 fps over the 45 s clip window.")}
    t0 = time.time()

    for slug, vid, dense in VIDEOS:
        log(f"== {slug} ({vid}) ==")
        meta = ytdlp_meta(vid)
        title = meta.get("title", "")
        uploader = meta.get("uploader", "")
        log(f"  title: {title} | uploader: {uploader} | "
            f"duration: {meta.get('duration')}s")
        stream_url = ytdlp_stream_url(vid)
        seg = os.path.join(STAGE, f"{slug}_seg.mp4")
        if segment_ok(seg):
            log(f"  segment already present and valid, reusing")
        else:
            r = run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                     "-i", stream_url, "-t", str(SEG_SECONDS),
                     "-c", "copy", seg])
            if r.returncode != 0:
                raise SystemExit(f"ffmpeg segment failed for {slug}: "
                                 f"{r.stderr[-400:]}")
        info = ffprobe(seg)
        vs = video_stream(info)
        fps = fps_of(vs)
        dur = float(info["format"].get("duration", 0))
        log(f"  segment: {dur:.1f}s, {vs['width']}x{vs['height']}, "
            f"{fps:.2f} fps, {vs['codec_name']}, "
            f"{os.path.getsize(seg)/1e6:.0f} MB")

        # ---- continuous clip (exact window, re-encode) ----
        clip = os.path.join(OUT, "clips", f"{slug}.mp4")
        r = run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                 "-ss", str(CLIP_START), "-i", seg, "-t", str(CLIP_SECONDS),
                 "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
                 "-pix_fmt", "yuv420p", "-an", clip])
        if r.returncode != 0:
            raise SystemExit(f"ffmpeg clip failed for {slug}: {r.stderr[-400:]}")
        cinfo = ffprobe(clip)
        cvs = video_stream(cinfo)
        clip_dur = float(cinfo["format"].get("duration", 0))
        clip_fps = fps_of(cvs)
        log(f"  clip: {clip_dur:.1f}s, {clip_fps:.2f} fps, "
            f"{os.path.getsize(clip)/1e6:.1f} MB")

        # ---- sparse frames: 1 per 2 s over the segment ----
        sparse_pat = os.path.join(OUT, "frames_sparse", f"{slug}_%04d.jpg")
        r = run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                 "-i", seg, "-vf", f"fps={SPARSE_FPS}",
                 "-q:v", str(max(2, int((100 - JPEG_Q) / 100 * 31))),
                 sparse_pat])
        if r.returncode != 0:
            raise SystemExit(f"sparse frames failed for {slug}: {r.stderr[-400:]}")
        sparse_files = sorted(
            f for f in os.listdir(os.path.join(OUT, "frames_sparse"))
            if f.startswith(slug + "_"))
        log(f"  sparse frames: {len(sparse_files)}")

        # ---- dense frames: 10 fps over the clip (2 clips) ----
        dense_files = []
        if dense:
            dense_pat = os.path.join(OUT, "frames_dense", f"{slug}_%04d.jpg")
            r = run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                     "-i", clip, "-vf", f"fps={DENSE_FPS}",
                     "-q:v", str(max(2, int((100 - JPEG_Q) / 100 * 31))),
                     dense_pat])
            if r.returncode != 0:
                raise SystemExit(f"dense frames failed for {slug}: "
                                 f"{r.stderr[-400:]}")
            dense_files = sorted(
                f for f in os.listdir(os.path.join(OUT, "frames_dense"))
                if f.startswith(slug + "_"))
            log(f"  dense frames: {len(dense_files)}")

        manifest["videos"].append({
            "slug": slug,
            "source_url": f"https://www.youtube.com/watch?v={vid}",
            "title": title,
            "uploader": uploader,
            "segment": {"start_s": 0, "duration_s": round(dur, 2),
                        "width": vs["width"], "height": vs["height"],
                        "fps": round(fps, 3), "codec": vs["codec_name"]},
            "clip": {"file": f"clips/{slug}.mp4",
                     "start_s": CLIP_START, "end_s": CLIP_START + CLIP_SECONDS,
                     "duration_s": round(clip_dur, 2),
                     "fps": round(clip_fps, 3),
                     "frames_at_source_fps": int(round(clip_dur * clip_fps))},
            "sparse_frames": {"dir": "frames_sparse",
                              "pattern": f"{slug}_%04d.jpg",
                              "count": len(sparse_files),
                              "interval_s": 2.0,
                              "time_of_frame_i_s": "i * 2.0 from segment start",
                              "files": sparse_files},
            "dense_frames": ({"dir": "frames_dense",
                              "pattern": f"{slug}_%04d.jpg",
                              "count": len(dense_files),
                              "fps": DENSE_FPS,
                              "time_of_frame_i_s":
                                  f"{CLIP_START} + i * 0.1 (clip-relative "
                                  f"i * 0.1)",
                              "files": dense_files} if dense else None),
        })

    # ---- totals ----
    total = 0
    counts = {"clips": 0, "sparse_frames": 0, "dense_frames": 0}
    for root, _, files in os.walk(OUT):
        for f in files:
            if f in ("manifest.json", "stats.json"):
                continue
            total += os.path.getsize(os.path.join(root, f))
            if root.endswith("clips"):
                counts["clips"] += 1
            elif root.endswith("frames_sparse"):
                counts["sparse_frames"] += 1
            elif root.endswith("frames_dense"):
                counts["dense_frames"] += 1
    stats = {"counts": counts, "total_bytes": total,
             "total_gb": round(total / 1e9, 3),
             "elapsed_seconds": round(time.time() - t0, 1)}
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    with open(os.path.join(OUT, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    log(f"DONE: {counts}, {total/1e9:.3f} GB in {time.time()-t0:.0f}s")
    log(f"output dir: {OUT}")


if __name__ == "__main__":
    main()
