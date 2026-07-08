"""
scripts/download_videos.py
=========================
Download the YouTube-SL-25 source videos from their video IDs with yt-dlp.
This is the FIRST step of the reproduction pipeline:

    download_videos.py  ->  extract_frames.py  ->  preprocess.py  ->  train.py

Because YouTube-SL-25 (and this release) distribute video *IDs* rather than the
videos themselves, run this against the released ID lists to reconstruct the
exact set of videos used in the paper. Videos removed from YouTube since
publication will simply be skipped (logged), which is the known reproducibility
limitation of any YouTube-sourced corpus.

Input
-----
--video_ids   Text file with one YouTube video ID per line
              (e.g. release/japanese/video_ids_train.txt). Multiple files may be
              passed; IDs are de-duplicated across them.

Output
------
  {output_dir}/{video_id}.mp4  (+ .vtt subtitle sidecars)

Requires ``yt-dlp`` on PATH ( pip install yt-dlp ).

Usage
-----
  python scripts/download_videos.py \\
      --video_ids release/japanese/video_ids_train.txt \\
                  release/japanese/video_ids_dev.txt \\
                  release/japanese/video_ids_test.txt \\
      --output_dir raw_videos/japanese
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def read_ids(paths) -> list:
    seen, ids = set(), []
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            vid = line.strip()
            if vid and not vid.startswith("#") and vid not in seen:
                seen.add(vid)
                ids.append(vid)
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Download YouTube-SL-25 videos from released video-ID lists (yt-dlp).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--video_ids", required=True, nargs="+",
                    help="One or more files with a YouTube video ID per line")
    ap.add_argument("--output_dir", required=True,
                    help="Directory to save {video_id}.mp4 (+ subtitles)")
    ap.add_argument("--subs", default="all",
                    help="yt-dlp --sub-langs value (e.g. 'all', 'ja', 'pl'; empty to disable)")
    ap.add_argument("--sleep", type=float, default=1.5,
                    help="Seconds to pause between downloads (be nice to the host)")
    ap.add_argument("--downloader", default="yt-dlp", help="yt-dlp or youtube-dl")
    args = ap.parse_args()

    if shutil.which(args.downloader) is None:
        sys.exit(f"[ERROR] '{args.downloader}' not found on PATH. Install with: pip install yt-dlp")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ids = read_ids(args.video_ids)
    print(f"[download_videos] {len(ids)} unique video IDs -> {out}")

    ok = skip = fail = 0
    for i, vid in enumerate(ids, 1):
        dest = out / f"{vid}.mp4"
        if dest.exists():
            skip += 1
            print(f"  [{i}/{len(ids)}] skip (exists) {vid}")
            continue
        url = f"https://www.youtube.com/watch?v={vid}"
        cmd = [args.downloader, url, "-o", f"{vid}.mp4", "--remux-video", "mp4", "--paths", str(out)]
        if args.subs:
            cmd += ["--write-subs", "--sub-langs", args.subs]
        rv = subprocess.call(cmd)
        if rv == 0:
            ok += 1
        else:
            fail += 1
            print(f"  [{i}/{len(ids)}] FAILED (removed/unavailable?) {vid}")
        time.sleep(args.sleep)

    print(f"[download_videos] done: ok={ok} skip={skip} failed={fail} "
          f"(failures are usually videos taken offline since publication)")


if __name__ == "__main__":
    main()
