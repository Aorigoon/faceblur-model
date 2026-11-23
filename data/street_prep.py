#!/usr/bin/env python3
"""Street/vlog TRAINING frames for FaceBlur v3 teacher labeling.

Downloads the first 5 minutes (720p, video-only) of 5 NEW public street
walking-tour YouTube videos — DIFFERENT videos from the 4 vlog-test eval
clips (TUBDzfl5Hrk, u68EWmtKZw0, hYs5BsEP2QQ, Fd-JRUM8pCM), which stay
EVAL-ONLY — then extracts dense frames at 3 fps, resized to max dim 640,
JPEG q85.

Output (in ~/workspace/faceblur-model/data/_staging/street/):
  frames/<slug>_NNNN.jpg     ~900 frames per video (~4,500 total)
  manifest.json              per-video source URL/title/uploader/license/
                             window/fps/frame counts

License note: all 5 videos are public YouTube walking tours under the
standard YouTube license (yt-dlp metadata `license` field is None for all;
a Creative Commons search found no identifiable CC-licensed walking-tour
video of this kind). Sources + license status are recorded per video in
manifest.json and in DATA-MANIFEST.md. Frames are for internal training
of the face-blur model only, never redistributed.

Usage: python3 street_prep.py   (runs in ~/workspace/faceblur-model/data/)
"""
import json
import os
import subprocess
import time

YTDLP = os.path.expanduser("~/.local/bin/yt-dlp")
BASE = os.path.dirname(os.path.abspath(__file__))
STAGE = os.path.join(BASE, "_staging", "street")
FRAMES = os.path.join(STAGE, "frames")

# slug, youtube id — all DIFFERENT from the 4 vlog-test eval videos
VIDEOS = [
    ("seoul_myeongdong", "K-Wmbnw_7AM"),
    ("paris_summer", "DgmktUJDi_E"),
    ("bangkok_night", "GhAJUYwjkU8"),
    ("hongkong_kowloon", "2M7LCKBNpBo"),
    ("mumbai_evening", "kWFagum6Y2Y"),
]
SEG_SECONDS = 300          # first 5 min of each video
EXTRACT_FPS = 3            # dense frames
MAX_DIM = 640
JPEG_Q = 85


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ytdlp_meta(video_id):
    # YouTube bot-checks this VM's IP intermittently (passes ~1 in 2-3
    # tries); retry with backoff instead of failing the whole run.
    url = f"https://www.youtube.com/watch?v={video_id}"
    last_err = ""
    for attempt in range(1, 7):
        r = run([YTDLP, "--no-check-certificates", "--js-runtimes", "node",
                 "--no-playlist", "--dump-json", url])
        if r.returncode == 0:
            try:
                return json.loads(r.stdout)
            except ValueError:
                last_err = "bad json"
        else:
            last_err = r.stderr[-300:]
        log(f"  yt-dlp meta attempt {attempt}/6 failed, "
            f"retrying in {30 * attempt}s")
        time.sleep(30 * attempt)
    raise SystemExit(f"yt-dlp metadata failed for {video_id} after 6 tries: "
                     f"{last_err}")


def ytdlp_stream_url(video_id):
    url = f"https://www.youtube.com/watch?v={video_id}"
    last_err = ""
    for attempt in range(1, 7):
        r = run([YTDLP, "--no-check-certificates", "--js-runtimes", "node",
                 "--no-playlist", "-g",
                 "-f", "bestvideo[height<=720][vcodec^=avc]/bestvideo[height<=720]",
                 url])
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip().splitlines()[0]
        last_err = r.stderr[-300:]
        log(f"  yt-dlp -g attempt {attempt}/6 failed, "
            f"retrying in {30 * attempt}s")
        time.sleep(30 * attempt)
    raise SystemExit(f"yt-dlp -g failed for {video_id} after 6 tries: "
                     f"{last_err}")


def segment_ok(seg):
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
    os.makedirs(FRAMES, exist_ok=True)
    manifest = {"videos": [], "notes": (
        "Training frames for FaceBlur v3 teacher labeling (BlazeFace). "
        "Sources are intentionally-public YouTube walking tours, DIFFERENT "
        "videos from the 4 vlog-test eval clips (eval-only, never train). "
        "Frames are NOT redistributed beyond the private Kaggle dataset.")}
    t0 = time.time()
    for slug, vid in VIDEOS:
        log(f"== {slug} ({vid}) ==")
        meta = ytdlp_meta(vid)
        title = meta.get("title", "")
        uploader = meta.get("uploader", "")
        license_ = meta.get("license")
        log(f"  title: {title} | uploader: {uploader} | "
            f"duration: {meta.get('duration')}s | license: {license_}")
        seg = os.path.join(STAGE, f"{slug}_seg.mp4")
        if segment_ok(seg):
            log("  segment already present and valid, reusing")
        else:
            # stream URLs can 403 (bot mitigation); retry with a fresh URL
            seg_ok = False
            for sattempt in range(1, 4):
                stream_url = ytdlp_stream_url(vid)
                r = run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                         "-i", stream_url, "-t", str(SEG_SECONDS),
                         "-c", "copy", seg])
                if r.returncode == 0 and segment_ok(seg):
                    seg_ok = True
                    break
                log(f"  ffmpeg segment attempt {sattempt}/3 failed, "
                    f"retrying with fresh URL in 60s: {r.stderr[-200:]}")
                try:
                    os.remove(seg)
                except OSError:
                    pass
                time.sleep(60)
            if not seg_ok:
                raise SystemExit(f"ffmpeg segment failed for {slug} "
                                 f"after 3 attempts")
        info = ffprobe(seg)
        vs = video_stream(info)
        fps = fps_of(vs)
        dur = float(info["format"].get("duration", 0))
        log(f"  segment: {dur:.1f}s, {vs['width']}x{vs['height']}, "
            f"{fps:.2f} fps, {os.path.getsize(seg)/1e6:.0f} MB")
        pat = os.path.join(FRAMES, f"{slug}_%04d.jpg")
        q = max(2, int((100 - JPEG_Q) / 100 * 31))
        vf = (f"fps={EXTRACT_FPS},"
              f"scale='min({MAX_DIM},iw)':-2")
        r = run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                 "-i", seg, "-vf", vf, "-q:v", str(q), pat])
        if r.returncode != 0:
            raise SystemExit(f"frame extract failed for {slug}: "
                             f"{r.stderr[-400:]}")
        files = sorted(f for f in os.listdir(FRAMES)
                       if f.startswith(slug + "_"))
        log(f"  frames: {len(files)}")
        manifest["videos"].append({
            "slug": slug,
            "source_url": f"https://www.youtube.com/watch?v={vid}",
            "video_id": vid,
            "title": title,
            "uploader": uploader,
            "license": license_,
            "license_note": ("Standard YouTube license (yt-dlp license "
                             "field None); no CC-licensed walking-tour "
                             "video of this kind was identifiable."),
            "segment": {"start_s": 0, "duration_s": round(dur, 2),
                        "width": vs["width"], "height": vs["height"],
                        "fps": round(fps, 3)},
            "frames": {"dir": "frames", "pattern": f"{slug}_%04d.jpg",
                       "count": len(files), "fps": EXTRACT_FPS,
                       "max_dim": MAX_DIM, "jpeg_quality": JPEG_Q},
        })
    total = sum(os.path.getsize(os.path.join(FRAMES, f))
                for f in os.listdir(FRAMES))
    stats = {"frames": sum(v["frames"]["count"]
                           for v in manifest["videos"]),
             "total_bytes": total,
             "elapsed_seconds": round(time.time() - t0, 1)}
    with open(os.path.join(STAGE, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    with open(os.path.join(STAGE, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    log(f"DONE: {stats['frames']} frames, {total/1e9:.3f} GB in "
        f"{time.time()-t0:.0f}s")
    log(f"output dir: {STAGE}")


if __name__ == "__main__":
    main()
