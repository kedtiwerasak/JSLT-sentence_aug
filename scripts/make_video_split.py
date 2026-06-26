"""
scripts/make_video_split.py
Re-split a labels set so that NO video appears in more than one split
(train/dev/test), removing the visual/signer leakage of sentence-level shuffling.

Why
----
The original splits were produced by shuffling the 26k *sentences* with a fixed
seed. Because features are stored per video and each video has ~25 sentences,
~100% of test videos also appeared in training (verified). This script rebuilds
the split at the *video* level: videos are shuffled (seeded) and greedily packed
to hit the target sentence ratios, while guaranteeing video-disjoint splits.

Signer-independence
-------------------
YouTube-SL-25 metadata (`data/metadata/{lang}.tsv`, `data/filter/{lang}_new.tsv`)
exposes only a YouTube *video* id, not a channel/uploader (signer) id, so a
strictly signer-independent split cannot be guaranteed from the provided files.
Video-independent splitting removes the visual leakage; to also guarantee
signer-independence, supply a {video_id -> channel_id} map via --channel_map and
the script will split on channel instead of video (see --group_key).

Input
-----
Source = the union of an existing 4-column labels tree
(sent_id  TAB  video_id  TAB  sentence  TAB  tokenized), e.g.
  data/labels/baseline/filtered/{train,dev,test}/labels.tsv

Output
------
  {out_dir}/{train,dev,test}/labels.tsv   (same 4-column format)
plus split_manifest.json listing the video ids per split (for reproducibility).

Example
-------
  python scripts/make_video_split.py \
    --src_dir "D:/SL_dataset/dataset/09YouTube-SL-25/data/labels/baseline/filtered" \
    --out_dir "D:/SL_dataset/dataset/09YouTube-SL-25/data/labels_vsplit/japanese/baseline/filtered" \
    --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Dict, List


HEADER_TOKENS = {"sent_id", "video_id", "id", "name", "sequence"}


def read_labels(path: Path) -> List[List[str]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) >= 2 and parts[0].strip() not in HEADER_TOKENS:
                rows.append(parts)
    return rows


def pool_source(src_dir: Path) -> List[List[str]]:
    """Union of train/dev/test labels.tsv under src_dir (order-stable, dedup by sent_id)."""
    seen, pool = set(), []
    for split in ("train", "dev", "test"):
        p = src_dir / split / "labels.tsv"
        if not p.exists():
            continue
        for r in read_labels(p):
            sid = r[0]
            if sid in seen:
                continue
            seen.add(sid)
            pool.append(r)
    return pool


def greedy_video_split(pool, ratios, seed, group_key_of):
    """Assign whole groups (videos/channels) to splits to approach sentence ratios."""
    groups: "OrderedDict[str, List[List[str]]]" = OrderedDict()
    for r in pool:
        groups.setdefault(group_key_of(r), []).append(r)

    keys = list(groups.keys())
    random.Random(seed).shuffle(keys)

    n_total = len(pool)
    targets = {"train": ratios[0] * n_total,
               "dev":   ratios[1] * n_total,
               "test":  ratios[2] * n_total}
    counts = defaultdict(int)
    assign: Dict[str, str] = {}
    # Greedy: put each group in the split currently furthest below its target.
    for k in keys:
        g = len(groups[k])
        deficit = {s: targets[s] - counts[s] for s in ("train", "dev", "test")}
        s = max(deficit, key=deficit.get)
        assign[k] = s
        counts[s] += g

    out = {"train": [], "dev": [], "test": []}
    for k in keys:
        out[assign[k]].extend(groups[k])
    return out, groups, assign


def main():
    ap = argparse.ArgumentParser(description="Video-/signer-independent re-split of a labels tree.")
    ap.add_argument("--src_dir", required=True, help="dir with {train,dev,test}/labels.tsv to pool from")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", default="0.8,0.1,0.1")
    ap.add_argument("--group_key", choices=["video", "channel"], default="video")
    ap.add_argument("--channel_map", default=None,
                    help="optional TSV 'video_id<TAB>channel_id' to enable signer-independent split")
    args = ap.parse_args()

    ratios = tuple(float(x) for x in args.ratios.split(","))
    assert abs(sum(ratios) - 1.0) < 1e-6, "ratios must sum to 1"

    src_dir = Path(args.src_dir)
    pool = pool_source(src_dir)
    if not pool:
        raise SystemExit(f"No labels found under {src_dir}")

    vid2chan = {}
    if args.group_key == "channel":
        if not args.channel_map:
            raise SystemExit("--group_key channel requires --channel_map video_id<TAB>channel_id")
        for r in read_labels(Path(args.channel_map)):
            vid2chan[r[0]] = r[1]
        key_of = lambda r: vid2chan.get(r[1], r[1])
    else:
        key_of = lambda r: r[1]   # video_id

    out, groups, assign = greedy_video_split(pool, ratios, args.seed, key_of)

    # Sanity: groups disjoint across splits
    gsets = {s: {key_of(r) for r in rows} for s, rows in out.items()}
    overlap = (gsets["train"] & gsets["test"]) | (gsets["train"] & gsets["dev"]) | (gsets["dev"] & gsets["test"])
    assert not overlap, f"GROUP LEAKAGE across splits: {len(overlap)} shared groups"

    out_dir = Path(args.out_dir)
    manifest = {"seed": args.seed, "ratios": ratios, "group_key": args.group_key,
                "n_sentences": len(pool), "n_groups": len(groups), "splits": {}}
    for split in ("train", "dev", "test"):
        d = out_dir / split
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "labels.tsv", "w", encoding="utf-8", newline="") as f:
            for r in out[split]:
                f.write("\t".join(r) + "\n")
        vids = sorted({r[1] for r in out[split]})
        manifest["splits"][split] = {"n_sent": len(out[split]),
                                     "n_videos": len(vids),
                                     "video_ids": vids}
    with open(out_dir / "split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    tot = len(pool)
    print(f"Source: {src_dir}  ({tot} sentences, {len(groups)} {args.group_key}s)")
    for split in ("train", "dev", "test"):
        n = len(out[split]); nv = len({r[1] for r in out[split]})
        print(f"  {split:<5} {n:>6} sent ({n/tot*100:4.1f}%)  {nv:>4} videos")
    print(f"  group-disjoint: OK (0 shared {args.group_key}s across splits)")
    print(f"Wrote -> {out_dir}")


if __name__ == "__main__":
    main()
