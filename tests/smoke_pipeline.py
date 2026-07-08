"""
tests/smoke_pipeline.py
=======================
End-to-end smoke test for the full reproduction pipeline on a tiny synthetic
dataset — NO downloads, NO GPU, runs in well under a minute. It exercises the
exact scripts used to reproduce the paper:

    extract_frames.py -> preprocess.py -> make_augmented_split.py
                      -> train.py -> evaluate.py

For each stage it prints PASS / FAIL and checks the expected artifacts. It does
NOT reproduce paper numbers (the data is random). Intermediate files are left
under tests/_smoke/ for inspection.

Run:
    python tests/smoke_pipeline.py
    (recommended inside the project env, e.g. `conda run -n transformer_slt python tests/smoke_pipeline.py`)
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
WORK = REPO / "tests" / "_smoke"
PY = sys.executable

# small closed vocabulary so the baseline-built vocab covers the augmented text
WORDS = ["hello", "world", "good", "morning", "thank", "you", "sign",
         "language", "nice", "day", "please", "help", "today", "learn", "friend"]


def banner(msg):
    print("\n" + "=" * 64 + f"\n  {msg}\n" + "=" * 64)


def run(step, cmd):
    print(f"\n$ {' '.join(str(c) for c in cmd)}")
    r = subprocess.run([str(c) for c in cmd], cwd=str(REPO),
                       capture_output=True, text=True)
    tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-8:])
    print(tail)
    if r.returncode != 0:
        raise RuntimeError(f"[{step}] exited {r.returncode}")
    return r


def make_video(path: Path, n_frames: int, color, size=64, fps=24):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
    rng = np.random.default_rng(sum(color))
    for _ in range(n_frames):
        noise = rng.integers(-15, 16, (size, size, 3), dtype=np.int16)
        frame = np.clip(np.array(color, np.int16) + noise, 0, 255).astype(np.uint8)
        vw.write(frame)
    vw.release()


def phrase(nrng):
    n = int(nrng.integers(3, 5))
    return " ".join(nrng.choice(WORDS, size=n, replace=True))


def build_synthetic():
    """Create tiny videos + filter/metadata/labels + a paraphrase jsonl."""
    import random
    rng = random.Random(0)
    nrng = np.random.default_rng(0)

    raw = WORK / "raw_videos"
    # 4 videos: 2 train, 1 dev, 1 test  (video-disjoint)
    videos = {"sv0": "train", "sv1": "train", "sv2": "dev", "sv3": "test"}
    per_video_sents = {"sv0": 3, "sv1": 3, "sv2": 2, "sv3": 2}
    fps = 24

    for vid in videos:
        make_video(raw / f"{vid}.mp4", n_frames=48, color=[rng.randint(30, 220) for _ in range(3)], fps=fps)

    # filter.tsv (usability labels): video_id, human_number, can_use, video_path
    filt = WORK / "filter.tsv"
    with open(filt, "w", encoding="utf-8") as f:
        f.write("video_id\thuman_number\tcan_use\tvideo_path\n")
        for vid in videos:
            f.write(f"{vid}\t1\t1\t{(raw / (vid + '.mp4')).as_posix()}\n")

    # metadata.tsv + baseline labels (per split) + paraphrase source
    meta = WORK / "metadata.tsv"
    split_rows = {"train": [], "dev": [], "test": []}
    jsonl = {}
    sid = 0
    with open(meta, "w", encoding="utf-8") as mf:
        mf.write("sent_id\tvideo_id\tvideo_path\tcaption_path\tstart\tend\tsentence\n")
        for vid, split in videos.items():
            for k in range(per_video_sents[vid]):
                sid += 1
                start = k * 0.6
                end = start + 0.55
                sent = phrase(nrng)
                ts = lambda s: f"00:00:{int(s):02d}.{int((s%1)*1000):03d}"
                mf.write(f"{sid}\t{vid}\t{vid}.mp4\t{vid}.vtt\t{ts(start)}\t{ts(end)}\t{sent}\n")
                split_rows[split].append((str(sid), vid, sent, sent))
                # paraphrases: reorder same words -> stays inside the vocab
                augs = [" ".join(nrng.permutation(sent.split())) for _ in range(2)]
                jsonl[str(sid)] = {"sent_id": sid, "original_sentence": sent,
                                   "augmented_sentences": augs,
                                   "tokenized_sentences": [sent] + augs}

    # baseline labels (4-col, no header — matches the release format)
    for split, rows in split_rows.items():
        p = WORK / "labels" / "baseline" / split / "labels.tsv"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")

    # paraphrase jsonl for one LLM (Qwen8B) — make_augmented_split reads {LLM}/{prefix}-{LLM}-10-data.jsonl
    jp = WORK / "labels_src" / "Qwen8B" / "jp-Qwen8B-10-data.jsonl"
    jp.parent.mkdir(parents=True, exist_ok=True)
    with open(jp, "w", encoding="utf-8") as f:
        for rec in jsonl.values():
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return sum(len(v) for v in split_rows.values())


def write_config():
    cfg = {
        "data": {
            "label_dir": str(WORK / "labels_vsplit" / "Qwen8B" / "filtered"),
            "features_dir": str(WORK / "preprocessed" / "features"),
            "preprocessed_dir": str(WORK / "preprocessed"),
            "video_path": str(WORK / "frames"),
            "max_frames": 16, "sampling": "uniform", "max_label_len": 16,
            "min_freq": 1, "resize": [64, 64], "batch_size": 4,
            "num_workers": 0, "pin_memory": False,
        },
        "model": {"d_model": 32, "nhead": 2, "num_encoder_layers": 1,
                  "num_decoder_layers": 1, "dim_feedforward": 64, "dropout": 0.1},
        "training": {"epochs": 2, "lr": 1e-3, "weight_decay": 0.0, "grad_clip": 1.0,
                     "warmup_steps": 2, "label_smoothing": 0.0, "use_amp": False,
                     "accumulate_grad_batches": 1, "log_interval": 1, "seed": 42,
                     "checkpoint_dir": str(WORK / "checkpoints"), "ckpt_metric": "wer"},
    }
    import yaml
    p = WORK / "config.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return p


def main():
    banner("SMOKE TEST — synthetic end-to-end pipeline")
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)

    results = []

    def step(name, fn):
        try:
            fn()
            results.append((name, True))
            print(f"\n  [PASS] {name}")
        except Exception as e:
            results.append((name, False))
            print(f"\n  [FAIL] {name}: {e}")
            raise

    # 0. synthetic data
    step("0. build synthetic data", lambda: (
        (lambda n: print(f"  created {n} sentences over 4 videos"))(build_synthetic())))

    # 1. extract frames
    def s_frames():
        run("extract_frames", [PY, "scripts/extract_frames.py",
            "--filter_tsv", WORK / "filter.tsv",
            "--metadata_tsv", WORK / "metadata.tsv",
            "--output_dir", WORK / "frames", "--max_frames", 16])
        folders = list((WORK / "frames").glob("*/"))
        jpgs = list((WORK / "frames").glob("*/*.jpg"))
        assert len(folders) == 10 and jpgs, f"frames missing (folders={len(folders)}, jpgs={len(jpgs)})"
        print(f"  {len(folders)} sentence frame folders, {len(jpgs)} jpg frames")
    step("1. extract_frames.py", s_frames)

    # 2. extract features
    def s_feats():
        run("preprocess", [PY, "scripts/preprocess.py",
            "--data_root", WORK / "labels" / "baseline",
            "--video_path", WORK / "frames",
            "--output_dir", WORK / "preprocessed",
            "--folder_key", "sent_id", "--backbone", "resnet18",
            "--resize", 64, 64, "--device", "cpu", "--no_stats"])
        npys = list((WORK / "preprocessed" / "features").glob("*.npy"))
        assert (WORK / "preprocessed" / "vocab.json").exists(), "vocab.json missing"
        assert (WORK / "preprocessed" / "preprocess_info.json").exists(), "preprocess_info.json missing"
        assert npys, "no feature .npy produced"
        print(f"  {len(npys)} feature .npy + vocab.json + preprocess_info.json")
    step("2. preprocess.py (ResNet features)", s_feats)

    # 3. build augmented labels
    def s_aug():
        run("make_augmented_split", [PY, "scripts/make_augmented_split.py",
            "--clean_base", WORK / "labels" / "baseline",
            "--jsonl_root", WORK / "labels_src", "--jsonl_prefix", "jp",
            "--out_root", WORK / "labels_vsplit"])
        base = (WORK / "labels" / "baseline" / "train" / "labels.tsv").read_text(encoding="utf-8").strip().splitlines()
        aug = (WORK / "labels_vsplit" / "Qwen8B" / "filtered" / "train" / "labels.tsv").read_text(encoding="utf-8").strip().splitlines()
        assert len(aug) > len(base), f"augmented train not larger ({len(aug)} vs {len(base)})"
        print(f"  augmented train {len(aug)-1} rows vs baseline {len(base)} (excl header)")
    step("3. make_augmented_split.py", s_aug)

    # 4. train
    def s_train():
        write_config()
        run("train", [PY, "scripts/train.py", "--config", WORK / "config.yaml",
            "--seed", 42, "--checkpoint_dir", WORK / "checkpoints",
            "--ckpt_metric", "wer", "--device", "cpu"])
        assert (WORK / "checkpoints" / "latest.pt").exists(), "latest.pt not saved"
        print("  checkpoints/latest.pt saved")
    step("4. train.py (2 epochs, CPU)", s_train)

    # 5. evaluate (decode + WER; metric suite skipped without evaluation_metrics)
    def s_eval():
        run("evaluate", [PY, "scripts/evaluate.py", "--config", WORK / "config.yaml",
            "--checkpoint", WORK / "checkpoints" / "latest.pt",
            "--output_dir", WORK / "results", "--split", "test",
            "--device", "cpu", "--beam_size", 1,
            "--skip_bert", "--skip_bleurt", "--skip_comet"])
        assert (WORK / "results" / "hyps.txt").exists(), "hyps.txt missing"
        assert (WORK / "results" / "wer.json").exists(), "wer.json missing"
        wer = json.loads((WORK / "results" / "wer.json").read_text())["wer_pct"]
        print(f"  decoded test set, hyps.txt + wer.json written (WER={wer:.1f}%)")
    step("5. evaluate.py (decode + WER)", s_eval)

    banner("SMOKE TEST SUMMARY")
    for name, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"\n  {sum(ok for _, ok in results)}/{len(results)} stages passed.")
    print(f"  Artifacts left under: {WORK}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nSMOKE TEST FAILED: {e}")
        sys.exit(1)
