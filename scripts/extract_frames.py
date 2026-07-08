"""
scripts/extract_frames.py
=========================
Extract per-sentence frame folders from downloaded sign-language videos.
This is the step BETWEEN downloading videos (scripts/download_videos.py) and
CNN feature extraction (scripts/preprocess.py):

    download_videos.py  ->  extract_frames.py  ->  preprocess.py  ->  train.py

For every sentence it seeks the segment [start, end] in its source video,
collects the frames in that range, uniformly subsamples to at most --max_frames
(128, matching the dataloader), and writes them as an image folder:

    {output_dir}/{sent_id}/0000.jpg, 0001.jpg, ...

Those per-sentence folders are exactly what preprocess.py consumes with
``--folder_key sent_id --video_path {output_dir}``.

Inputs
------
--filter_tsv    video_id -> video_path list (>=4 tab cols; col1=video_id, col4=path).
                This is the manual usability filter: keep only usable (Label-1) videos.
--metadata_tsv  per-sentence timing: >=6 tab cols; col1=sent_id, col2=video_id,
                col5=start, col6=end  ('HH:MM:SS.mmm').

Both accept an optional header row (skipped automatically).

Usage
-----
  python scripts/extract_frames.py \\
      --filter_tsv   data/filter/japanese_new.tsv \\
      --metadata_tsv data/metadata/japanese.tsv \\
      --output_dir   output/japanese \\
      --max_frames   128
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np


# ── Timestamp / sampling helpers ────────────────────────────────────────────────

def ts_to_seconds(ts: str) -> float:
    """'HH:MM:SS.mmm' or 'MM:SS.mmm' or 'SS.mmm' → float seconds."""
    parts = ts.strip().split(":")
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s)
    if len(parts) == 2:
        m, s = parts
        return int(m) * 60 + float(s)
    return float(parts[0])


def sample_indices(total: int, max_frames):
    """Uniform subsample to max_frames (mirrors data/dataset.py)."""
    if total <= 0:
        return np.array([], dtype=np.int64)
    if max_frames is None or total <= max_frames:
        return np.arange(total, dtype=np.int64)
    return np.round(np.linspace(0, total - 1, max_frames)).astype(np.int64)


# ── TSV loaders ─────────────────────────────────────────────────────────────────

def load_filter(tsv_path: Path) -> dict:
    """Return {video_id: video_path} for all rows in the usability filter TSV."""
    mapping: dict = {}
    with open(tsv_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if parts[0].lower() in ("video_id", "id"):
                continue
            if len(parts) < 4:
                continue
            mapping[parts[0].strip()] = parts[3].strip()
    return mapping


def load_metadata(tsv_path: Path) -> list:
    """Return [{sent_id, video_id, start_sec, end_sec}, ...] from metadata TSV."""
    rows = []
    with open(tsv_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if parts[0].lower() in ("sent_id", "id"):
                continue
            if len(parts) < 6:
                continue
            rows.append({
                "sent_id":   parts[0].strip(),
                "video_id":  parts[1].strip(),
                "start_sec": ts_to_seconds(parts[4].strip()),
                "end_sec":   ts_to_seconds(parts[5].strip()),
            })
    return rows


# ── Frame extraction ────────────────────────────────────────────────────────────

def extract_sentence_frames(cap, fps: float, start_sec: float, end_sec: float):
    import cv2
    start_frame = int(round(start_sec * fps))
    end_frame = int(round(end_sec * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    for _ in range(end_frame - start_frame + 1):
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)   # BGR uint8
    return frames


def save_frames(frames, indices, out_dir: Path) -> None:
    import cv2
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, idx in enumerate(indices):
        cv2.imwrite(str(out_dir / f"{i:04d}.jpg"), frames[idx])


def setup_logger(output_dir: Path) -> logging.Logger:
    log_dir = output_dir.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fmt = logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_dir / f"extract_{ts}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger = logging.getLogger("extract_frames")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Extract per-sentence frame folders from sign-language videos.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--filter_tsv", required=True,
                    help="Usability filter TSV: col1=video_id, col4=video_path")
    ap.add_argument("--metadata_tsv", required=True,
                    help="Metadata TSV: col1=sent_id, col2=video_id, col5=start, col6=end")
    ap.add_argument("--output_dir", required=True,
                    help="Output root; writes {output_dir}/{sent_id}/0000.jpg ...")
    ap.add_argument("--max_frames", type=int, default=128,
                    help="Uniformly subsample each segment to at most this many frames "
                         "(use 0 to keep every frame)")
    args = ap.parse_args()

    import cv2  # noqa: F401  (validate the dependency early)

    output_dir = Path(args.output_dir)
    max_frames = None if args.max_frames in (0, None) else args.max_frames
    log = setup_logger(output_dir)

    video_map = load_filter(Path(args.filter_tsv))
    metadata = load_metadata(Path(args.metadata_tsv))
    metadata = [r for r in metadata if r["video_id"] in video_map]
    log.info("Videos in filter: %d | sentences to extract: %d", len(video_map), len(metadata))

    by_video: dict = defaultdict(list)
    for row in metadata:
        by_video[row["video_id"]].append(row)

    done = skipped = errors = 0
    for v_idx, (video_id, sentences) in enumerate(by_video.items(), 1):
        pending = [s for s in sentences if not (output_dir / s["sent_id"]).exists()]
        if not pending:
            skipped += len(sentences)
            continue

        video_path = video_map[video_id]
        if not Path(video_path).exists():
            log.error("[%d/%d] VIDEO NOT FOUND %s (%s)", v_idx, len(by_video), video_id, video_path)
            errors += len(pending)
            continue

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            log.error("[%d/%d] CANNOT OPEN %s", v_idx, len(by_video), video_path)
            errors += len(pending)
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        log.info("[%d/%d] %s  fps=%.2f  extract=%d", v_idx, len(by_video), video_id, fps, len(pending))

        for row in pending:
            try:
                frames = extract_sentence_frames(cap, fps, row["start_sec"], row["end_sec"])
                if not frames:
                    log.warning("  sent_id=%s no frames in [%.2f,%.2f]",
                                row["sent_id"], row["start_sec"], row["end_sec"])
                    errors += 1
                    continue
                idxs = sample_indices(len(frames), max_frames)
                save_frames(frames, idxs, output_dir / row["sent_id"])
                done += 1
            except Exception as exc:
                log.error("  sent_id=%s error: %s", row["sent_id"], exc)
                errors += 1
        cap.release()

    log.info("DONE  extracted=%d  skipped=%d  errors=%d", done, skipped, errors)


if __name__ == "__main__":
    main()
