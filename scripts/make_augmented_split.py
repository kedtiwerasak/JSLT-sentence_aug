"""
scripts/make_augmented_split.py
Regenerate the augmented label sets (per-LLM + ALLMs, V1 + V2) on a given
video-independent baseline split, from the jp-{LLM}-10-data.jsonl paraphrase files.

Reproduces the original data layout exactly:
  {out_root}/{LLM}/filtered/{train,dev,test}/labels.tsv          (V1: aug train, orig dev/test)
  {out_root}/{LLM}/filetered_in_dev/{train,dev,test}/labels.tsv  (V2: aug train, aug dev, orig test)
for LLM in {Llama8B, Qwen8B, Gemma9B} and the pooled ALLMs.

Each labels.tsv: header + per sent_id, the original row first
(sent_id, video_id, original_sentence, tokenized_original), then one row per
augmentation (augmented_sentences[i], tokenized_sentences[i+1]), all sharing
sent_id + video_id. ALLMs = concat(baseline, 3 LLMs) deduplicated on all columns
(matches data/labels/ALLMs/combine.py).

Originals + video_ids come from the clean baseline split (which already holds
sent_id, video_id, sentence, tokenized); augmentations come from the jsonl.

Example
-------
  python scripts/make_augmented_split.py \
    --clean_base "D:/SL_dataset/dataset/09YouTube-SL-25/data/labels_vsplit/japanese/baseline/filtered" \
    --jsonl_root "D:/SL_dataset/dataset/09YouTube-SL-25/data/labels" \
    --jsonl_prefix jp \
    --out_root    "D:/SL_dataset/dataset/09YouTube-SL-25/data/labels_vsplit/japanese"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

LLMS = ["Llama8B", "Qwen8B", "Gemma9B"]
HEADER = ["sent_id", "video_id", "sentence", "tokenized_sentences"]
HEADER_TOKENS = {"sent_id", "video_id", "id", "name", "sequence"}


def _clean(s: str) -> str:
    return s.replace("\t", " ").replace("\n", " ").strip()


def read_base_split(clean_base: Path, split: str):
    """Clean baseline split rows: [sent_id, video_id, sentence, tokenized] (originals)."""
    rows = []
    p = clean_base / split / "labels.tsv"
    for line in open(p, encoding="utf-8"):
        c = line.rstrip("\n").split("\t")
        if len(c) >= 4 and c[0].strip() not in HEADER_TOKENS:
            rows.append([c[0].strip(), c[1].strip(), _clean(c[2]), _clean(c[3])])
    return rows


def load_jsonl(path: Path):
    """sent_id(str) -> list of (aug_sentence, aug_tokenized) pairs."""
    d = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        sid = str(r["sent_id"])
        aug = r.get("augmented_sentences", []) or []
        tok = r.get("tokenized_sentences", []) or []
        tok_aug = tok[1:]                       # tok[0] is the original
        d[sid] = [( _clean(a), _clean(t)) for a, t in zip(aug, tok_aug)]
    return d


def aug_rows(base_rows, jsonl):
    """Originals + their augmentations, in per-sentence order."""
    out = []
    for sid, vid, sent, tok in base_rows:
        out.append([sid, vid, sent, tok])              # original first
        for asent, atok in jsonl.get(sid, []):
            if asent and atok:
                out.append([sid, vid, asent, atok])
    return out


def dedup(rows):
    """drop_duplicates on all 4 columns, preserving first occurrence (== pandas default)."""
    seen, out = set(), []
    for r in rows:
        key = tuple(r)
        if key not in seen:
            seen.add(key); out.append(r)
    return out


def write_labels(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\t".join(HEADER) + "\n")
        for r in rows:
            f.write("\t".join(r) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Regenerate augmented label sets on a clean baseline split.")
    ap.add_argument("--clean_base", required=True, help="clean baseline/filtered dir with {train,dev,test}/labels.tsv")
    ap.add_argument("--jsonl_root", required=True, help="dir containing {LLM}/{prefix}-{LLM}-10-data.jsonl")
    ap.add_argument("--jsonl_prefix", default="jp", help="jsonl filename prefix (jp for japanese, pl for polish, etc.)")
    ap.add_argument("--out_root", required=True, help="output root; writes {LLM}/{filtered,filetered_in_dev}/...")
    args = ap.parse_args()

    clean_base = Path(args.clean_base)
    jsonl_root = Path(args.jsonl_root)
    out_root = Path(args.out_root)

    base = {s: read_base_split(clean_base, s) for s in ("train", "dev", "test")}
    print(f"clean baseline split: train={len(base['train'])} dev={len(base['dev'])} test={len(base['test'])}")

    per_llm_train = {}     # for ALLMs pooling
    per_llm_v2dev = {}

    for llm in LLMS:
        jp = jsonl_root / llm / f"{args.jsonl_prefix}-{llm}-10-data.jsonl"
        if not jp.exists():
            print(f"  [skip] {llm}: jsonl not found ({jp})"); continue
        j = load_jsonl(jp)
        tr = aug_rows(base["train"], j)
        dv_aug = aug_rows(base["dev"], j)
        per_llm_train[llm] = tr
        per_llm_v2dev[llm] = dv_aug

        # V1 (filtered): aug train, orig dev, orig test
        write_labels(out_root / llm / "filtered" / "train" / "labels.tsv", tr)
        write_labels(out_root / llm / "filtered" / "dev"   / "labels.tsv", base["dev"])
        write_labels(out_root / llm / "filtered" / "test"  / "labels.tsv", base["test"])
        # V2 (filetered_in_dev): aug train, aug dev, orig test
        write_labels(out_root / llm / "filetered_in_dev" / "train" / "labels.tsv", tr)
        write_labels(out_root / llm / "filetered_in_dev" / "dev"   / "labels.tsv", dv_aug)
        write_labels(out_root / llm / "filetered_in_dev" / "test"  / "labels.tsv", base["test"])
        print(f"  {llm}: train={len(tr)} (V1 dev={len(base['dev'])}, V2 dev={len(dv_aug)})")

    # ALLMs = concat(baseline, 3 LLMs) deduped on all columns (matches combine.py)
    if per_llm_train:
        allms_train = dedup(base["train"] + [r for llm in LLMS if llm in per_llm_train for r in per_llm_train[llm]])
        allms_v2dev = dedup(base["dev"]   + [r for llm in LLMS if llm in per_llm_v2dev for r in per_llm_v2dev[llm]])
        write_labels(out_root / "ALLMs" / "filtered" / "train" / "labels.tsv", allms_train)
        write_labels(out_root / "ALLMs" / "filtered" / "dev"   / "labels.tsv", base["dev"])
        write_labels(out_root / "ALLMs" / "filtered" / "test"  / "labels.tsv", base["test"])
        write_labels(out_root / "ALLMs" / "filetered_in_dev" / "train" / "labels.tsv", allms_train)
        write_labels(out_root / "ALLMs" / "filetered_in_dev" / "dev"   / "labels.tsv", allms_v2dev)
        write_labels(out_root / "ALLMs" / "filetered_in_dev" / "test"  / "labels.tsv", base["test"])
        print(f"  ALLMs: train={len(allms_train)} (V2 dev={len(allms_v2dev)})")

    print(f"Wrote augmented label sets -> {out_root}/{{Llama8B,Qwen8B,Gemma9B,ALLMs}}/{{filtered,filetered_in_dev}}")


if __name__ == "__main__":
    main()
