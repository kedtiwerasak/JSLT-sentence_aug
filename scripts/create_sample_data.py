"""
scripts/create_sample_data.py
==============================
Generate synthetic sample data for testing the full TransformerSLT pipeline.

Creates
-------
  data/raw/
    train/labels.tsv   (40 samples, 20 unique videos)
    dev/labels.tsv     (10 samples, 10 unique videos)
    test/labels.tsv    (10 samples, 10 unique videos)
    videos/
      {video_id}.mp4   (synthetic colored videos, 60-180 frames, 224x224)

The videos contain random colored frames with per-video base color so
each video_id produces visually distinct feature vectors after CNN extraction.

Usage
-----
  python scripts/create_sample_data.py
  python scripts/create_sample_data.py --output_dir data/raw --fps 25 --size 224

After this, run the full pipeline:
  python scripts/preprocess.py --data_root data/raw --video_path data/raw/videos --output_dir data/preprocessed
  python scripts/train.py --config configs/transformer_slt_config.yaml
  python scripts/evaluate.py --config configs/transformer_slt_config.yaml --checkpoint checkpoints/transformer_slt/best.pt --output_dir results/test
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ── Sample sentences (short sign-language-style phrases) ─────────────────────

SENTENCES = [
    ("good morning", "good morning"),
    ("thank you very much", "thank you very much"),
    ("how are you today", "how are you today"),
    ("my name is john", "my name is john"),
    ("nice to meet you", "nice to meet you"),
    ("i am fine", "i am fine"),
    ("please help me", "please help me"),
    ("where is the bathroom", "where is the bathroom"),
    ("i do not understand", "i do not understand"),
    ("can you repeat that", "can you repeat that"),
    ("yes i agree", "yes i agree"),
    ("no thank you", "no thank you"),
    ("see you later", "see you later"),
    ("have a nice day", "have a nice day"),
    ("what is your name", "what is your name"),
    ("i am hungry", "i am hungry"),
    ("the weather is nice", "the weather is nice"),
    ("i need help", "i need help"),
    ("excuse me please", "excuse me please"),
    ("i am sorry", "i am sorry"),
    ("good afternoon", "good afternoon"),
    ("good evening", "good evening"),
    ("how much does it cost", "how much does it cost"),
    ("i want water", "i want water"),
    ("turn left here", "turn left here"),
    ("go straight ahead", "go straight ahead"),
    ("stop right there", "stop right there"),
    ("come with me", "come with me"),
    ("wait a moment", "wait a moment"),
    ("i understand now", "i understand now"),
    ("that is correct", "that is correct"),
    ("i am learning sign language", "i am learning sign language"),
    ("she is my friend", "she is my friend"),
    ("he works here", "he works here"),
    ("we are a family", "we are a family"),
    ("this is delicious", "this is delicious"),
    ("i love you", "i love you"),
    ("be careful please", "be careful please"),
    ("the meeting starts at nine", "the meeting starts at nine"),
    ("i will be back soon", "i will be back soon"),
]


# ═══════════════════════════════════════════════════════════════════════════════
# VIDEO GENERATION
# ═══════════════════════════════════════════════════════════════════════════════

def make_video(
    path: str,
    num_frames: int,
    base_color: tuple,
    size: int = 224,
    fps: int = 25,
) -> None:
    """
    Write a synthetic .mp4 with `num_frames` frames.
    Each frame = base_color + small random noise (simulates motion).
    """
    try:
        import cv2
    except ImportError:
        raise ImportError("pip install opencv-python")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (size, size))

    rng = np.random.default_rng(seed=int(base_color[0] * 1000))
    r, g, b = base_color  # float [0,1]

    for _ in range(num_frames):
        # Base color frame + per-pixel noise
        noise = rng.integers(-20, 21, size=(size, size, 3), dtype=np.int16)
        frame = np.clip(
            np.array([b * 255, g * 255, r * 255], dtype=np.float32) + noise,
            0, 255,
        ).astype(np.uint8)
        frame = np.broadcast_to(frame, (size, size, 3)).copy()
        writer.write(frame)

    writer.release()


# ═══════════════════════════════════════════════════════════════════════════════
# TSV WRITER
# ═══════════════════════════════════════════════════════════════════════════════

def write_tsv(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# sent_id\tvideo_id\tsentence\ttokenized_sentences\n")
        for sent_id, video_id, sentence, tokenized in rows:
            f.write(f"{sent_id}\t{video_id}\t{sentence}\t{tokenized}\n")
    print(f"  Wrote {len(rows)} rows -> {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="Generate synthetic sample data for TransformerSLT")
    p.add_argument("--output_dir", default="data/raw")
    p.add_argument("--fps",        type=int, default=25)
    p.add_argument("--size",       type=int, default=224, help="Frame size (H=W)")
    p.add_argument("--seed",       type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    rng  = random.Random(args.seed)

    out  = Path(args.output_dir)
    vid_dir = out / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 55)
    print("  TransformerSLT - Sample Data Generator")
    print("=" * 55)
    print(f"  output_dir : {out.resolve()}")
    print(f"  frame size : {args.size}x{args.size}  fps={args.fps}")
    print("=" * 55)

    # -- Assign sentences to splits -------------------------------------------
    # train: 40 samples across 20 unique videos (2 sentences per video)
    # dev  : 10 samples, 10 unique videos
    # test : 10 samples, 10 unique videos
    all_sent = list(SENTENCES)
    rng.shuffle(all_sent)

    # 20 videos for train (video_t000 - video_t019), each gets 2 sentences
    # 10 for dev (video_d000 - video_d009)
    # 10 for test (video_e000 - video_e009)
    train_videos = [f"video_t{i:03d}" for i in range(20)]
    dev_videos   = [f"video_d{i:03d}" for i in range(10)]
    test_videos  = [f"video_e{i:03d}" for i in range(10)]
    all_videos   = train_videos + dev_videos + test_videos

    # Assign sentence pairs
    sent_iter = iter(all_sent * 2)   # enough sentences for all splits

    train_rows, dev_rows, test_rows = [], [], []

    # train: 2 sentences per video
    sent_idx = 0
    for vid in train_videos:
        for k in range(2):
            sentence, tokenized = all_sent[sent_idx % len(all_sent)]
            sent_idx += 1
            row_id = f"train_{vid}_{k}"
            train_rows.append((row_id, vid, sentence, tokenized))

    # dev: 1 sentence per video
    for vid in dev_videos:
        sentence, tokenized = all_sent[sent_idx % len(all_sent)]
        sent_idx += 1
        row_id = f"dev_{vid}"
        dev_rows.append((row_id, vid, sentence, tokenized))

    # test: 1 sentence per video
    for vid in test_videos:
        sentence, tokenized = all_sent[sent_idx % len(all_sent)]
        sent_idx += 1
        row_id = f"test_{vid}"
        test_rows.append((row_id, vid, sentence, tokenized))

    # -- Write TSV files -------------------------------------------------------
    print("\n  Writing label files ...")
    write_tsv(out / "train" / "labels.tsv", train_rows)
    write_tsv(out / "dev"   / "labels.tsv", dev_rows)
    write_tsv(out / "test"  / "labels.tsv", test_rows)

    # -- Generate videos -------------------------------------------------------
    print(f"\n  Generating {len(all_videos)} synthetic videos ...")
    try:
        import cv2
        has_cv2 = True
    except ImportError:
        has_cv2 = False
        print("  [WARN] opencv-python not found - skipping video generation.")
        print("         Install it with: pip install opencv-python")

    if has_cv2:
        # Give each video a distinct base color (evenly spread around HSV hue circle)
        for i, vid in enumerate(all_videos):
            vpath = vid_dir / f"{vid}.mp4"
            if vpath.exists():
                print(f"    [skip] {vid}.mp4 already exists")
                continue

            hue   = (i / len(all_videos)) * 360          # 0-360
            base  = _hsv_to_rgb(hue, 0.6, 0.8)           # (R,G,B) float [0,1]
            nfr   = rng.randint(80, 180)                  # variable length
            make_video(str(vpath), nfr, base, size=args.size, fps=args.fps)
            print(f"    {vid}.mp4   {nfr} frames")

    # -- Summary ---------------------------------------------------------------
    print(f"""
  Done!
  -------------------------------------------------------
  data/raw/
    train/labels.tsv   {len(train_rows)} rows  ({len(train_videos)} unique videos)
    dev/labels.tsv     {len(dev_rows)} rows  ({len(dev_videos)} unique videos)
    test/labels.tsv    {len(test_rows)} rows  ({len(test_videos)} unique videos)
    videos/            {len(all_videos)} .mp4 files
  -------------------------------------------------------

  Next steps:
    1. python scripts/preprocess.py \\
           --data_root  data/raw \\
           --video_path data/raw/videos \\
           --output_dir data/preprocessed \\
           --backbone   resnet50

    2. python scripts/train.py --config configs/transformer_slt_config.yaml

    3. python scripts/evaluate.py \\
           --config    configs/transformer_slt_config.yaml \\
           --checkpoint checkpoints/transformer_slt/best.pt \\
           --output_dir results/test
""")


def _hsv_to_rgb(h: float, s: float, v: float) -> tuple:
    """Convert HSV (h in [0,360], s,v in [0,1]) to RGB tuple of floats [0,1]."""
    h = h % 360
    c = v * s
    x = c * (1 - abs((h / 60) % 2 - 1))
    m = v - c
    if   h < 60:  r, g, b = c, x, 0
    elif h < 120: r, g, b = x, c, 0
    elif h < 180: r, g, b = 0, c, x
    elif h < 240: r, g, b = 0, x, c
    elif h < 300: r, g, b = x, 0, c
    else:         r, g, b = c, 0, x
    return (r + m, g + m, b + m)


if __name__ == "__main__":
    main()
