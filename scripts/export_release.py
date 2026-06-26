"""
scripts/export_release.py
Build a reproducibility bundle for release (reviewer #2 point #6).

Exports, per language + split:
  - video_ids_{train,dev,test}.txt   (YouTube video IDs actually used)
  - sent_ids_{train,dev,test}.txt    (sentence IDs per split)
  - split_manifest.json              (seed, ratios, counts)
and copies the augmenter paraphrase files (jp-{LLM}-10-data.jsonl) if present.

Releasing video IDs (not the videos) sidesteps the YouTube-SL-25 redistribution
issue while letting others reconstruct the exact split; releasing the *.jsonl
paraphrases makes the augmented target sentences reproducible.

Usage
-----
  python scripts/export_release.py \
    --labels_dir "D:/SL_dataset/dataset/09YouTube-SL-25/data/labels_vsplit/japanese/baseline/filtered" \
    --aug_root   "D:/SL_dataset/dataset/09YouTube-SL-25/data/labels" \
    --language   japanese \
    --out_dir    release
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def read_cols(p: Path):
    sent_ids, video_ids = [], []
    with open(p, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                sent_ids.append(parts[0]); video_ids.append(parts[1])
    return sent_ids, video_ids


def main():
    ap = argparse.ArgumentParser(description="Export reproducibility bundle (video/sent IDs + augmentations).")
    ap.add_argument("--labels_dir", required=True, help="dir with {train,dev,test}/labels.tsv (e.g. the clean split)")
    ap.add_argument("--aug_root", default=None, help="data/labels root containing {LLM}/jp-{LLM}-10-data.jsonl")
    ap.add_argument("--language", default="japanese")
    ap.add_argument("--out_dir", default="release")
    args = ap.parse_args()

    labels_dir = Path(args.labels_dir)
    out = Path(args.out_dir) / args.language
    out.mkdir(parents=True, exist_ok=True)

    manifest = {"language": args.language, "source": str(labels_dir), "splits": {}}
    for split in ("train", "dev", "test"):
        p = labels_dir / split / "labels.tsv"
        if not p.exists():
            continue
        sids, vids = read_cols(p)
        uv = sorted(set(vids))
        (out / f"video_ids_{split}.txt").write_text("\n".join(uv), encoding="utf-8")
        (out / f"sent_ids_{split}.txt").write_text("\n".join(sids), encoding="utf-8")
        manifest["splits"][split] = {"n_sent": len(sids), "n_videos": len(uv)}

    # carry over the split_manifest.json if the split produced one
    src_manifest = labels_dir / "split_manifest.json"
    if src_manifest.exists():
        manifest["split_manifest"] = json.loads(src_manifest.read_text(encoding="utf-8"))

    # copy augmenter paraphrase jsonl files
    if args.aug_root:
        aug_root = Path(args.aug_root)
        aug_out = out / "augmentations"; aug_out.mkdir(exist_ok=True)
        copied = []
        for llm in ("Llama8B", "Qwen8B", "Gemma9B", "ALLMs"):
            for jp in aug_root.glob(f"{llm}/*-10-data.jsonl"):
                shutil.copy2(jp, aug_out / jp.name); copied.append(jp.name)
        manifest["augmentation_files"] = sorted(copied)

    (out / "split_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    (out / "USABILITY_CRITERIA.md").write_text(
        "# Manual usability classification (YouTube-SL-25 JSL subset)\n\n"
        "Each retrieved video was assigned one of four labels by visual inspection; "
        "only **Label 1 (usable)** videos were kept (filter file: "
        "`data/filter/<language>_new.tsv`, column `can_use == 1`; `human_number` = "
        "number of signers visible).\n\n"
        "| Label | Description | Action |\n|---|---|---|\n"
        "| 0 | Unusable (>1 signer visible) | excluded |\n"
        "| 1 | Usable (single signer)      | **kept** |\n"
        "| 2 | Masked / no face visible    | excluded (facial expressions are grammatically meaningful in sign languages) |\n"
        "| 3 | Unsure (singing, inserted pictures, non-standard visuals) | excluded |\n",
        encoding="utf-8")

    print(f"Wrote release bundle -> {out}")
    for split, s in manifest["splits"].items():
        print(f"  {split:<5} {s['n_sent']:>6} sent  {s['n_videos']:>4} videos")
    if args.aug_root:
        print(f"  augmentation files copied: {len(manifest.get('augmentation_files', []))}")


if __name__ == "__main__":
    main()
