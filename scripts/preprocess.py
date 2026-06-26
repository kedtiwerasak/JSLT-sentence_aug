"""
scripts/preprocess.py
=====================
Extract per-frame CNN features from raw videos for TransformerSLT training.

This script must be run before training.  It:
  1. Reads split TSV files (train/dev/test labels.tsv)
  2. Locates each video_id as a .mp4 file or a frame folder
  3. Decodes the full video sequence (up to --max_frames if set)
  4. Extracts per-frame features using a CNN backbone (default: ResNet-50)
  5. Saves (T, feat_dim) float32 arrays as .npy files
  6. Copies/converts label TSVs to the output directory
  7. Builds a vocabulary from tokenized_sentences in the training split
  8. Saves channel statistics (mean/std) for normalisation

Input layout
------------
  data_root/
    train/labels.tsv         ← sent_id TAB video_id TAB sentence TAB tokenized
    dev/labels.tsv
    test/labels.tsv           (optional)
    {video_id}.mp4            ← OR  videos/{video_id}.mp4
    {video_id}/               ← OR frame folder  {video_id}/*.png|jpg

Output layout
-------------
  output_dir/
    features/
      {video_id}.npy          ← (T, feat_dim) float32
    train/labels.tsv
    dev/labels.tsv
    test/labels.tsv
    vocab.json
    stats.json                ← feature mean / std per channel

Supported backbones
-------------------
  resnet50  (default)  → feat_dim = 2048
  resnet18             → feat_dim = 512
  efficientnet_b0      → feat_dim = 1280
  efficientnet_b7      → feat_dim = 2560

Usage
-----
  python scripts/preprocess.py \\
      --data_root  data/raw \\
      --output_dir data/preprocessed \\
      --video_path data/raw/videos \\
      --backbone   resnet50 \\
      --batch_size 32 \\
      --num_workers 4
      --folder_key sent_id

  # Re-extract everything (overwrite .npy)
  python scripts/preprocess.py ... --overwrite
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # fix OpenMP/shm.dll conflict on Windows

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset import read_labels_tsv


# ═══════════════════════════════════════════════════════════════════════════════
# VIDEO / FRAME UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
VIDEO_EXTS = [".mp4", ".avi", ".mov", ".mkv"]


def find_source(lookup_id: str, video_path: Path) -> Tuple[str, str]:
    """
    Return (source_path, kind) where kind is 'video' or 'frames'.
    lookup_id can be video_id or sent_id depending on --folder_key.
    Raises FileNotFoundError if nothing is found.
    """
    for ext in VIDEO_EXTS:
        for base in [video_path, video_path / "videos"]:
            p = base / f"{lookup_id}{ext}"
            if p.is_file():
                return str(p), "video"
    frame_dir = video_path / lookup_id
    if frame_dir.is_dir():
        return str(frame_dir), "frames"
    raise FileNotFoundError(
        f"No video found for '{lookup_id}' under '{video_path}'.\n"
        f"  Checked: {video_path}/{lookup_id}.mp4 (and .avi/.mov/.mkv)\n"
        f"           {video_path}/videos/{lookup_id}.mp4\n"
        f"           {video_path}/{lookup_id}/  (frame folder)"
    )


def _sorted_images(folder: Path) -> List[Path]:
    return sorted(
        [f for f in folder.iterdir()
         if f.is_file() and f.suffix.lower() in IMAGE_EXTS],
        key=lambda f: f.name,
    )


def _sample_indices(total: int, max_frames: Optional[int]) -> np.ndarray:
    """Uniform sampling or full sequence (when max_frames is None)."""
    if max_frames is None or total <= max_frames:
        return np.arange(total, dtype=np.int64)
    return np.round(np.linspace(0, total - 1, max_frames)).astype(np.int64)


def decode_frames(
    src_path: str,
    kind: str,
    resize: Tuple[int, int],
    max_frames: Optional[int],
) -> np.ndarray:
    """
    Decode video or frame folder into (T, H, W, 3) float32 [0,1].
    T = full sequence length (or up to max_frames with uniform sampling).
    """
    try:
        import cv2
    except ImportError:
        raise ImportError("pip install opencv-python")

    H, W = resize

    if kind == "video":
        cap = cv2.VideoCapture(src_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {src_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            total = 0
            while cap.grab():
                total += 1
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        indices = set(_sample_indices(total, max_frames).tolist())
        frames, fi = [], 0
        while fi <= max(indices) if indices else False:
            ok, frame = cap.read()
            if not ok:
                break
            if fi in indices:
                frame = cv2.resize(frame, (W, H))
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame.astype(np.float32) / 255.0)
            fi += 1
        cap.release()

    else:  # frames folder
        img_paths = _sorted_images(Path(src_path))
        if not img_paths:
            raise FileNotFoundError(f"No images in {src_path}")
        indices = _sample_indices(len(img_paths), max_frames)
        frames = []
        for idx in indices:
            img = cv2.imread(str(img_paths[idx]))
            if img is None:
                continue
            img = cv2.resize(img, (W, H))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            frames.append(img.astype(np.float32) / 255.0)

    if not frames:
        return np.zeros((1, H, W, 3), dtype=np.float32)
    return np.stack(frames)   # (T, H, W, 3)


# ═══════════════════════════════════════════════════════════════════════════════
# CNN BACKBONE
# ═══════════════════════════════════════════════════════════════════════════════

def build_backbone(name: str):
    """Return (model, feat_dim, preprocess_fn) ready for feature extraction."""
    import torch
    import torchvision.transforms.functional as TF

    # Imagenet normalisation
    MEAN = torch.tensor([0.485, 0.456, 0.406])
    STD  = torch.tensor([0.229, 0.224, 0.225])

    def _normalize(frames_nchw: "torch.Tensor") -> "torch.Tensor":
        return (frames_nchw - MEAN.view(1, 3, 1, 1).to(frames_nchw.device)) / \
               STD.view(1, 3, 1, 1).to(frames_nchw.device)

    import torchvision.models as M
    if name == "resnet50":
        model = M.resnet50(weights=M.ResNet50_Weights.IMAGENET1K_V1)
        feat_dim = 2048
        model = torch.nn.Sequential(*list(model.children())[:-1])  # remove FC
    elif name == "resnet18":
        model = M.resnet18(weights=M.ResNet18_Weights.IMAGENET1K_V1)
        feat_dim = 512
        model = torch.nn.Sequential(*list(model.children())[:-1])
    elif name == "efficientnet_b0":
        model = M.efficientnet_b0(weights=M.EfficientNet_B0_Weights.IMAGENET1K_V1)
        feat_dim = 1280
        model = torch.nn.Sequential(model.features, model.avgpool)
    elif name == "efficientnet_b7":
        model = M.efficientnet_b7(weights=M.EfficientNet_B7_Weights.IMAGENET1K_V1)
        feat_dim = 2560
        model = torch.nn.Sequential(model.features, model.avgpool)
    else:
        raise ValueError(f"Unsupported backbone '{name}'. "
                         "Choose: resnet50, resnet18, efficientnet_b0, efficientnet_b7")

    model.eval()
    return model, feat_dim, _normalize


# ═══════════════════════════════════════════════════════════════════════════════
# PER-VIDEO EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

def extract_features(
    src_path: str,
    kind: str,
    model,
    feat_dim: int,
    normalize_fn,
    resize: Tuple[int, int],
    max_frames: Optional[int],
    batch_size: int,
    device: "torch.device",
) -> np.ndarray:
    """
    Extract CNN features for one video.

    Returns: (T, feat_dim) float32 numpy array.
    """
    import torch

    # Decode frames → (T, H, W, 3) float32 [0,1]
    frames_np = decode_frames(src_path, kind, resize, max_frames)  # (T, H, W, 3)
    T = frames_np.shape[0]

    # Convert to (T, 3, H, W) tensor
    frames_t = torch.from_numpy(frames_np).permute(0, 3, 1, 2)  # (T, 3, H, W)

    all_feats = []
    for start in range(0, T, batch_size):
        chunk = frames_t[start: start + batch_size].to(device)
        chunk = normalize_fn(chunk)
        with torch.no_grad():
            feat = model(chunk)                    # (B, feat_dim, 1, 1) or (B, feat_dim)
        feat = feat.view(feat.size(0), -1)         # (B, feat_dim)
        all_feats.append(feat.cpu().numpy())

    return np.concatenate(all_feats, axis=0).astype(np.float32)  # (T, feat_dim)


# ═══════════════════════════════════════════════════════════════════════════════
# COLLECT UNIQUE VIDEO IDs
# ═══════════════════════════════════════════════════════════════════════════════

def collect_items(
    data_root: Path,
    splits: List[str],
    video_path: Path,
    folder_key: str = "video_id",
) -> Dict[str, Tuple[str, str, str]]:
    """
    Scan all split TSVs and return {feature_stem: (src_path, kind, video_id)}.

    When folder_key='video_id' (default): deduplicate by video_id, feature saved
    as features/{video_id}.npy  (same as before).

    When folder_key='sent_id': one entry per row, feature saved as
    features/{sent_id}.npy, frame folder looked up as {video_path}/{sent_id}/.
    """
    result: Dict[str, Tuple[str, str, str]] = {}
    for split in splits:
        tsv = data_root / split / "labels.tsv"
        for row in read_labels_tsv(tsv):
            if folder_key == "sent_id":
                lookup = row["sent_id"]
            else:
                lookup = row["video_id"]
            if lookup in result:
                continue
            try:
                src, kind = find_source(lookup, video_path)
                result[lookup] = (src, kind, row["video_id"])
            except FileNotFoundError as e:
                print(f"  [WARN] {e}")
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# COPY LABEL FILES
# ═══════════════════════════════════════════════════════════════════════════════

def copy_labels(
    data_root: Path,
    output_dir: Path,
    splits: List[str],
    failed: Set[str],
    folder_key: str = "video_id",
) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for split in splits:
        src_tsv = data_root / split / "labels.tsv"
        if not src_tsv.exists():
            print(f"  [WARN] Missing: {src_tsv}")
            counts[split] = 0
            continue
        rows = read_labels_tsv(src_tsv)
        kept = [r for r in rows if r[folder_key] not in failed]
        out_dir = output_dir / split
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / "labels.tsv"
        with open(dst, "w", encoding="utf-8") as f:
            f.write("# sent_id\tvideo_id\tsentence\ttokenized_sentences\n")
            for r in kept:
                f.write(f"{r['sent_id']}\t{r['video_id']}\t{r['sentence']}\t{r['tokenized']}\n")
        counts[split] = len(kept)
        print(f"  {split:<8}  {len(kept)} rows  → {dst}")
    return counts


# ═══════════════════════════════════════════════════════════════════════════════
# VOCABULARY
# ═══════════════════════════════════════════════════════════════════════════════

def build_vocab_from_tsv(train_tsv: Path, output_dir: Path, min_freq: int = 1) -> None:
    from utils.vocab import Vocabulary
    rows = read_labels_tsv(train_tsv)
    vocab = Vocabulary()
    vocab.build_from_tokenized([r["tokenized"] for r in rows], min_freq=min_freq)
    vp = output_dir / "vocab.json"
    vocab.save(str(vp))
    print(f"\n  Vocabulary: {len(vocab)} tokens  → {vp}")


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE STATISTICS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_stats(features_dir: Path, output_dir: Path, max_samples: int = 2000) -> None:
    npy_files = sorted(features_dir.glob("*.npy"))[:max_samples]
    if not npy_files:
        return
    print(f"\n  Computing feature statistics over {len(npy_files)} files …")
    s1 = s2 = n = None
    for p in npy_files:
        arr  = np.load(str(p)).astype(np.float64)  # (T, D)
        if s1 is None:
            D  = arr.shape[1]
            s1 = np.zeros(D)
            s2 = np.zeros(D)
            n  = 0
        s1 += arr.sum(0)
        s2 += (arr ** 2).sum(0)
        n  += arr.shape[0]
    mean = s1 / n
    std  = np.sqrt(np.clip(s2 / n - mean ** 2, 0, None))
    std  = np.where(std < 1e-8, 1.0, std)
    sp = output_dir / "stats.json"
    with open(sp, "w") as f:
        json.dump({"mean": mean.tolist(), "std": std.tolist()}, f)
    print(f"  Stats → {sp}")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Extract CNN features from raw videos for TransformerSLT training.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data_root",   required=True,
                   help="Root dir with train/dev/test subdirs each containing labels.tsv")
    p.add_argument("--video_path",  required=True,
                   help="Directory containing raw videos ({video_id}.mp4) or frame folders")
    p.add_argument("--output_dir",  required=True,
                   help="Output directory for vocab.json / stats.json / preprocess_info.json")
    p.add_argument("--features_dir", default=None,
                   help="Where to save .npy feature files. "
                        "Defaults to {output_dir}/features if omitted. "
                        "Set this to a shared path to reuse features across experiments.")
    p.add_argument("--backbone",    default="resnet50",
                   choices=["resnet50", "resnet18", "efficientnet_b0", "efficientnet_b7"])
    p.add_argument("--resize",      nargs=2, type=int, default=[224, 224],
                   metavar=("H", "W"), help="Frame resize before CNN")
    p.add_argument("--batch_size",  type=int, default=32,
                   help="Frames per CNN forward pass")
    p.add_argument("--max_frames",  type=int, default=None,
                   help="Cap frames per video during extraction (None = full sequence). "
                        "Recommended: leave as None and let the dataloader sample.")
    p.add_argument("--splits",      nargs="+", default=["train", "dev", "test"])
    p.add_argument("--num_workers", type=int, default=0,
                   help="Parallel video workers (0 = single process)")
    p.add_argument("--min_freq",    type=int, default=1,
                   help="Minimum token frequency for vocabulary")
    p.add_argument("--device",      default="cuda",
                   help="Device for CNN inference (cuda/cpu)")
    p.add_argument("--folder_key",  default="video_id",
                   choices=["video_id", "sent_id"],
                   help="Which TSV column to use when locating frame folders. "
                        "Use 'sent_id' when frames are stored as {video_path}/{sent_id}/")
    p.add_argument("--no_copy_labels", action="store_true",
                   help="Skip copying labels.tsv to output_dir. "
                        "Use this when training reads labels directly from data_root.")
    p.add_argument("--overwrite",   action="store_true",
                   help="Re-extract even if .npy already exists")
    p.add_argument("--no_stats",    action="store_true")
    return p.parse_args()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    import torch

    args         = parse_args()
    data_root    = Path(args.data_root)
    video_path   = Path(args.video_path)
    output_dir   = Path(args.output_dir)
    features_dir = Path(args.features_dir) if args.features_dir else output_dir / "features"
    output_dir.mkdir(parents=True, exist_ok=True)
    features_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    resize = tuple(args.resize)

    print("\n" + "=" * 60)
    print("  TransformerSLT — CNN Feature Extraction")
    print("=" * 60)
    print(f"  data_root    : {data_root}")
    print(f"  video_path   : {video_path}")
    print(f"  output_dir   : {output_dir}")
    print(f"  features_dir : {features_dir}")
    print(f"  backbone   : {args.backbone}")
    print(f"  resize     : {resize}")
    print(f"  max_frames : {args.max_frames or 'full sequence (recommended)'}")
    print(f"  device     : {device}")
    print("=" * 60)

    # ── Build CNN backbone ────────────────────────────────────────────────────
    print("\n  Loading backbone …")
    model, feat_dim, normalize_fn = build_backbone(args.backbone)
    model = model.to(device)
    print(f"  Feature dim: {feat_dim}")

    # ── Collect items to extract ──────────────────────────────────────────────
    print("\n  Scanning label files …")
    print(f"  folder_key : {args.folder_key}")
    item_map = collect_items(data_root, args.splits, video_path, args.folder_key)
    print(f"  Items to process: {len(item_map)}")

    # ── Extract features ──────────────────────────────────────────────────────
    print(f"\n  Extracting features …")
    failed: Set[str] = set()   # feature stems that failed (for copy_labels filtering)
    ok = skip = err = 0
    t0 = time.time()
    total = len(item_map)

    def _bar(i: int, elapsed: float) -> str:
        pct   = i / total
        filled = int(30 * pct)
        bar   = "#" * filled + "-" * (30 - filled)
        eta   = (elapsed / i * (total - i)) if i else 0
        return (f"  [{bar}] {i}/{total} ({pct*100:.0f}%)  "
                f"ok={ok} skip={skip} err={err}  "
                f"elapsed={elapsed:.0f}s  eta={eta:.0f}s")

    for i, (stem, (src_path, kind, _)) in enumerate(item_map.items(), 1):
        out_npy = features_dir / f"{stem}.npy"
        if not args.overwrite and out_npy.exists():
            skip += 1
            print(f"\r{_bar(i, time.time()-t0)}  [skip]  ", end="", flush=True)
            continue
        try:
            feats = extract_features(
                src_path, kind, model, feat_dim, normalize_fn,
                resize, args.max_frames, args.batch_size, device,
            )
            np.save(str(out_npy), feats)
            ok += 1
            print(f"\r{_bar(i, time.time()-t0)}  [ok]    ", end="", flush=True)
        except Exception as e:
            failed.add(stem)
            err += 1
            print(f"\r{_bar(i, time.time()-t0)}  ", end="", flush=True)
            print(f"\n    [ERR] {stem}: {e}")

    print()   # newline after final \r

    print(f"\n  Done: {ok} extracted  |  {skip} skipped  |  {err} errors")

    # ── Copy label files (optional) ───────────────────────────────────────────
    counts: Dict[str, int] = {}
    if args.no_copy_labels:
        print("\n  Skipping label copy (--no_copy_labels). "
              "Training will read labels directly from data_root.")
        for split in args.splits:
            tsv = data_root / split / "labels.tsv"
            rows = read_labels_tsv(tsv)
            counts[split] = len([r for r in rows if r[args.folder_key] not in failed])
    else:
        print("\n  Copying label files …")
        counts = copy_labels(data_root, output_dir, args.splits, failed,
                             folder_key=args.folder_key)

    # ── Vocabulary ────────────────────────────────────────────────────────────
    # Build vocab from data_root/train/labels.tsv (works with or without copy)
    train_tsv = (output_dir / "train" / "labels.tsv") if not args.no_copy_labels \
                else (data_root / "train" / "labels.tsv")
    if train_tsv.exists():
        build_vocab_from_tsv(train_tsv, output_dir, min_freq=args.min_freq)

    # ── Statistics ────────────────────────────────────────────────────────────
    if not args.no_stats:
        compute_stats(features_dir, output_dir)

    print("\n  Summary:")
    for split, cnt in counts.items():
        print(f"    {split:<8} {cnt} rows")
    print(f"  Feature dim   : {feat_dim}")
    print(f"  Total time    : {time.time()-t0:.1f}s")
    print(f"  Features      : {features_dir}")
    print(f"  Metadata      : {output_dir}\n")

    # Write backbone info so train.py can read feat_dim automatically
    info = {"backbone": args.backbone, "feat_dim": feat_dim,
            "features_dir": str(features_dir)}
    with open(output_dir / "preprocess_info.json", "w") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
