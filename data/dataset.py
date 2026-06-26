"""
data/dataset.py
TransformerSLT dataset — loads pre-extracted CNN features + 4-column TSV labels.

TSV format (tab-separated, one row per sentence)
-------------------------------------------------
  sent_id  TAB  video_id  TAB  sentence  TAB  tokenized_sentences

  sent_id            : unique sentence identifier
  video_id           : matches the stem of the feature file / video file
  sentence           : raw (untokenized) sentence text  — used as eval reference
  tokenized_sentences: space-separated tokens          — used for vocab & training

Feature resolution order for video_id
--------------------------------------
  1. {preprocessed_dir}/features/{video_id}.npy  ← pre-extracted (recommended)
  2. {video_path}/{video_id}.mp4                 ← raw video (on-the-fly, slow)
  3. {video_path}/{video_id}/                    ← raw frame folder (on-the-fly)

Run scripts/preprocess.py first to build the .npy cache for fast loading.

Temporal sampling
-----------------
  All returned feature tensors have exactly max_frames time steps.
  If T_full < max_frames  → last frame is repeated to pad.
  If T_full > max_frames  → uniform subsampling.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from utils.vocab import Vocabulary

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

HEADER_TOKENS = {"sent_id", "video_id", "id", "name", "sequence"}


# ═══════════════════════════════════════════════════════════════════════════════
# TEMPORAL SAMPLING
# ═══════════════════════════════════════════════════════════════════════════════

def sample_indices(
    total: int,
    max_frames: int,
    sampling: str = "uniform",
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    if total <= 0:
        return np.zeros(max_frames, dtype=np.int64)
    if total <= max_frames:
        idx = np.arange(total, dtype=np.int64)
        pad = np.full(max_frames - total, total - 1, dtype=np.int64)
        return np.concatenate([idx, pad])
    if sampling == "head":
        return np.arange(max_frames, dtype=np.int64)
    if sampling == "uniform":
        return np.round(np.linspace(0, total - 1, max_frames)).astype(np.int64)
    if sampling == "random":
        _rng = rng or np.random.default_rng()
        return np.sort(_rng.choice(total, size=max_frames, replace=False).astype(np.int64))
    raise ValueError(f"Unknown sampling '{sampling}'. Choose uniform/head/random.")


# ═══════════════════════════════════════════════════════════════════════════════
# TSV READER
# ═══════════════════════════════════════════════════════════════════════════════

def read_labels_tsv(path: Path) -> List[Dict]:
    """
    Read a 4-column TSV: sent_id, video_id, sentence, tokenized_sentences.
    Also accepts the legacy 3-column format (sent_id, video_id, sentence) by
    treating sentence as both sentence and tokenized_sentences.
    """
    rows: List[Dict] = []
    if not path.exists():
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if parts[0].strip().lower() in HEADER_TOKENS:
                continue
            if len(parts) >= 4:
                sent_id  = parts[0].strip()
                video_id = parts[1].strip()
                sentence = parts[2].strip()
                tokenized = "\t".join(parts[3:]).strip()
            elif len(parts) == 3:
                sent_id  = parts[0].strip()
                video_id = parts[1].strip()
                sentence = parts[2].strip()
                tokenized = sentence
            elif len(parts) == 2:
                video_id  = parts[0].strip()
                sentence  = parts[1].strip()
                sent_id   = video_id
                tokenized = sentence
            else:
                continue
            rows.append({
                "sent_id":   sent_id,
                "video_id":  video_id,
                "sentence":  sentence,
                "tokenized": tokenized,
            })
    return rows


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE RESOLVER
# ═══════════════════════════════════════════════════════════════════════════════

def resolve_feature_path(
    video_id: str,
    preprocessed_dir: Optional[Path],
    video_path: Optional[Path],
    sent_id: Optional[str] = None,
    features_dir: Optional[Path] = None,
) -> Tuple[str, str]:
    """
    Find the data for video_id (with optional sent_id fallback).

    Returns (path, kind) where kind is:
      'npy'    — pre-extracted feature file (T, feat_dim)
      'video'  — raw video file (.mp4 / .avi / …)
      'frames' — raw frame folder

    Lookup order:
      1. features_dir/{video_id}.npy     (if features_dir provided)
      2. features_dir/{sent_id}.npy      (if features_dir + sent_id provided)
      3. preprocessed_dir/features/{video_id}.npy
      4. preprocessed_dir/features/{sent_id}.npy
      5. {video_path}/{video_id}.mp4 …
      6. {video_path}/{video_id}/
      7. {video_path}/{sent_id}/
    """
    ids_to_try = [video_id] + ([sent_id] if sent_id and sent_id != video_id else [])

    # 1+2. Dedicated features_dir (separate from preprocessed_dir)
    if features_dir is not None:
        for lookup in ids_to_try:
            npy = features_dir / f"{lookup}.npy"
            if npy.is_file():
                return str(npy), "npy"

    # 3+4. Pre-extracted .npy inside preprocessed_dir/features/
    if preprocessed_dir is not None:
        for lookup in ids_to_try:
            npy = preprocessed_dir / "features" / f"{lookup}.npy"
            if npy.is_file():
                return str(npy), "npy"

    # 3+4+5. Raw video / frame folder
    if video_path is not None:
        for lookup in ids_to_try:
            for ext in VIDEO_EXTS:
                vp = video_path / f"{lookup}{ext}"
                if vp.is_file():
                    return str(vp), "video"
        for lookup in ids_to_try:
            fp = video_path / lookup
            if fp.is_dir():
                return str(fp), "frames"

    tried = ", ".join(ids_to_try)
    raise FileNotFoundError(
        f"No data found for video_id='{video_id}' (also tried: {tried}).\n"
        f"  Searched:\n"
        f"    {features_dir}/{{id}}.npy\n" if features_dir else ""
        f"    {preprocessed_dir}/features/{{id}}.npy\n"
        f"    {video_path}/{{id}}.mp4  (and other video extensions)\n"
        f"    {video_path}/{{id}}/\n"
        f"Run scripts/preprocess.py to create the .npy feature cache."
    )


# ═══════════════════════════════════════════════════════════════════════════════
# ON-THE-FLY RAW LOADING (fallback when .npy is missing)
# ═══════════════════════════════════════════════════════════════════════════════

def _load_raw_frames(path: str, kind: str, resize: Tuple[int, int]) -> np.ndarray:
    """Load raw RGB frames as (T, H, W, 3) float32 [0,1]. Fallback only."""
    try:
        import cv2
    except ImportError:
        raise ImportError(
            "opencv-python is required for raw video loading. "
            "Run: pip install opencv-python"
        )
    H, W = resize
    if kind == "video":
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {path}")
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (W, H))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame.astype(np.float32) / 255.0)
        cap.release()
        return np.stack(frames) if frames else np.zeros((1, H, W, 3), np.float32)
    else:  # frames folder
        paths = sorted(
            [p for p in Path(path).iterdir()
             if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
            key=lambda p: p.name,
        )
        if not paths:
            raise FileNotFoundError(f"No images in frame folder: {path}")
        frames = []
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            img = cv2.resize(img, (W, H))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            frames.append(img.astype(np.float32) / 255.0)
        return np.stack(frames) if frames else np.zeros((1, H, W, 3), np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class TransformerSLTDataset:
    """
    Parameters
    ----------
    label_file : str
        Path to labels.tsv (4-column: sent_id, video_id, sentence, tokenized).
    preprocessed_dir : str | None
        Directory containing features/{video_id}.npy files.
        If None, falls back to raw video loading.
    video_path : str | None
        Root directory of raw videos / frame folders.
        Required when preprocessed_dir is None or .npy is missing.
    vocab : Vocabulary | None
        If None, built from tokenized_sentences in this split.
    max_frames : int
        Temporal output length (default 128).
    max_label_len : int
        Maximum target sequence length (including BOS/EOS).
    sampling : str
        Frame sampling strategy: 'uniform' | 'head' | 'random'.
    resize : (H, W)
        Resize for raw frame fallback loading (ignored when using .npy).
    transform : callable | None
        Optional numpy transform applied to the feature array.
    """

    def __init__(
        self,
        label_file: str,
        preprocessed_dir: Optional[str] = None,
        video_path: Optional[str] = None,
        vocab: Optional[Vocabulary] = None,
        max_frames: int = 128,
        max_label_len: int = 128,
        sampling: str = "uniform",
        resize: Tuple[int, int] = (224, 224),
        transform: Optional[Callable] = None,
        features_dir: Optional[str] = None,
    ) -> None:
        self.label_file       = Path(label_file)
        self.preprocessed_dir = Path(preprocessed_dir) if preprocessed_dir else None
        self.video_path       = Path(video_path) if video_path else None
        self.features_dir     = Path(features_dir) if features_dir else None
        self.max_frames      = max_frames
        self.max_label_len   = max_label_len
        self.sampling        = sampling
        self.resize          = resize
        self.transform       = transform

        if sampling not in ("uniform", "head", "random"):
            raise ValueError(f"sampling must be uniform/head/random, got '{sampling}'")

        self.samples: List[Dict] = self._load_and_resolve()

        if vocab is None:
            vocab = Vocabulary()
            vocab.build_from_tokenized([s["tokenized"] for s in self.samples])
        self.vocab = vocab

    def _load_and_resolve(self) -> List[Dict]:
        rows = read_labels_tsv(self.label_file)
        samples: List[Dict] = []
        missing: set = set()

        for row in rows:
            vid = row["video_id"]
            if vid in missing:
                continue
            try:
                feat_path, feat_kind = resolve_feature_path(
                    vid, self.preprocessed_dir, self.video_path,
                    sent_id=row["sent_id"],
                    features_dir=self.features_dir,
                )
            except FileNotFoundError as e:
                missing.add(vid)
                print(f"  [WARN] Skipping video_id='{vid}': {e}")
                continue

            samples.append({
                "sent_id":   row["sent_id"],
                "video_id":  vid,
                "sentence":  row["sentence"],
                "tokenized": row["tokenized"],
                "feat_path": feat_path,
                "feat_kind": feat_kind,
            })

        if missing:
            print(f"  [WARN] {len(missing)} video_ids skipped (missing data).")
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        s = self.samples[idx]

        # ── Load features ──────────────────────────────────────────────────────
        if s["feat_kind"] == "npy":
            arr = np.load(s["feat_path"]).astype(np.float32)   # (T_full, feat_dim)
        else:
            # Raw video / frame folder — load RGB and return as (T, H*W*3) placeholder
            # NOTE: for production use, run preprocess.py to build .npy features.
            arr = _load_raw_frames(s["feat_path"], s["feat_kind"], self.resize)
            # Flatten spatial dims: (T, H, W, 3) → (T, H*W*3)
            arr = arr.reshape(arr.shape[0], -1)

        # ── Temporal sampling ──────────────────────────────────────────────────
        T_full = arr.shape[0]
        indices = sample_indices(T_full, self.max_frames, sampling=self.sampling)
        features = arr[indices]   # (max_frames, feat_dim)

        if self.transform is not None:
            features = self.transform(features)

        # ── Encode target ──────────────────────────────────────────────────────
        ids = self.vocab.encode(s["tokenized"], add_special=True)
        ids = ids[:self.max_label_len]
        ids += [self.vocab.pad_idx] * (self.max_label_len - len(ids))

        import torch
        return {
            "features":  torch.from_numpy(features),                # (T, feat_dim)
            "label":     torch.tensor(ids, dtype=torch.long),       # (max_label_len,)
            "sent_id":   s["sent_id"],
            "video_id":  s["video_id"],
            "sentence":  s["sentence"],
            "tokenized": s["tokenized"],
        }

    def summary(self) -> str:
        return (
            f"TransformerSLTDataset | {self.label_file.name} | "
            f"samples={len(self.samples)} | vocab={len(self.vocab)} | "
            f"max_frames={self.max_frames} | sampling={self.sampling}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# COLLATE
# ═══════════════════════════════════════════════════════════════════════════════

def collate_fn(batch: List[Dict]) -> Dict:
    import torch
    return {
        "features":  torch.stack([b["features"] for b in batch]),   # (B, T, D)
        "label":     torch.stack([b["label"]    for b in batch]),   # (B, L)
        "sent_id":   [b["sent_id"]   for b in batch],
        "video_id":  [b["video_id"]  for b in batch],
        "sentence":  [b["sentence"]  for b in batch],
        "tokenized": [b["tokenized"] for b in batch],
    }
