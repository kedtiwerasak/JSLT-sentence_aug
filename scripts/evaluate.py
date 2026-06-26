"""
scripts/evaluate.py
===================
Full evaluation of a trained TransformerSLT model.

Metrics computed
----------------
  Statistic-based (fast, no GPU):
    BLEU-4, chrF, chrF++, ROUGE-2, ROUGE-L, METEOR, WER

  Model-based (requires --eval_metrics_dir):
    BERT-Score, BLEURT, COMET

Outputs
-------
  {output_dir}/
    statistic_scores.csv   — per-sentence BLEU/chrF/chrF++/ROUGE/METEOR
    wer.json               — corpus WER
    ml_bert_scores.csv     — BERTScore F1 (optional)
    ml_bleurt_scores.csv   — BLEURT (optional)
    ml_comet_scores.csv    — COMET (optional)
    ml_scores.csv          — combined ML scores (optional)
    hyps.txt               — one hypothesis per line
    refs.txt               — one reference per line

Usage
-----
  python scripts/evaluate.py \\
      --config    configs/transformer_slt_config.yaml \\
      --checkpoint checkpoints/best.pt \\
      --split     test \\
      --output_dir results/test \\
      --eval_metrics_dir ./evaluation_metrics

  # Skip heavy ML metrics:
  python scripts/evaluate.py ... --skip_bleurt --skip_comet --skip_bert

  # Use beam search:
  python scripts/evaluate.py ... --beam_size 4
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # fix OpenMP/shm.dll conflict on Windows

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
from data.dataset import TransformerSLTDataset, collate_fn, read_labels_tsv
from models.transformer_slt import TransformerSLT
from utils.vocab import Vocabulary
from utils.metrics import word_error_rate


# ═══════════════════════════════════════════════════════════════════════════════
# INFERENCE
# ═══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def run_inference(
    model: TransformerSLT,
    loader: DataLoader,
    vocab: Vocabulary,
    device: torch.device,
    beam_size: int = 1,
) -> tuple[List[str], List[str], List[str]]:
    """
    Returns (refs, hyps, sent_ids).
    refs  = tokenized reference sentences (space-separated tokens)
    hyps  = decoded hypotheses (space-separated tokens)
    """
    model.eval()
    refs: List[str] = []
    hyps: List[str] = []
    sent_ids: List[str] = []

    for batch in loader:
        src   = batch["features"].to(device, non_blocking=True)
        label = batch["label"]     # (B, L) on CPU is fine for decoding ref

        if beam_size > 1:
            preds_list = []
            for b in range(src.size(0)):
                pred = model.beam_decode(
                    src[b:b+1], vocab.bos_idx, vocab.eos_idx,
                    beam_size=beam_size,
                )
                preds_list.append(pred[0].tolist())
        else:
            preds = model.greedy_decode(src, vocab.bos_idx, vocab.eos_idx)
            preds_list = [preds[i].tolist() for i in range(preds.size(0))]

        for i in range(label.size(0)):
            ref = vocab.decode(label[i].tolist())
            hyp = vocab.decode(preds_list[i]) if i < len(preds_list) else ""
            refs.append(ref)
            hyps.append(hyp)
        sent_ids.extend(batch["sent_id"])

    return refs, hyps, sent_ids


# ═══════════════════════════════════════════════════════════════════════════════
# METRIC RUNNERS
# ═══════════════════════════════════════════════════════════════════════════════

def run_statistic_metrics(refs: List[str], hyps: List[str]) -> "pd.DataFrame":
    import pandas as pd
    from statistic_base import cal_bleu, cal_chrf, cal_meteor, cal_rouge, rouge2list

    print("  Running BLEU, chrF, chrF++, ROUGE, METEOR …")
    df = pd.DataFrame()
    df["BLEU"]   = cal_bleu(refs, hyps)
    df["chrF"]   = cal_chrf(refs, hyps)
    df["chrF++"] = cal_chrf(refs, hyps, word_n_gram=2)

    rouge_scores = cal_rouge(refs, hyps)
    rouge_types  = list(rouge_scores[0].keys())     # ['rouge2', 'rougeL']

    for rt in rouge_types:
        cols = list(rouge2list(rouge_scores, rt))   # list of (P, R, F1) tuples
        df[f"{rt}_P"]  = [c[0] for c in cols]
        df[f"{rt}_R"]  = [c[1] for c in cols]
        df[f"{rt}_F1"] = [c[2] for c in cols]

    df["METEOR"] = cal_meteor(refs, hyps)
    return df


def run_bert_score(refs: List[str], hyps: List[str]) -> "pd.DataFrame":
    import pandas as pd
    from lm_base import cal_bert_score
    print("  Running BERTScore …")
    df = pd.DataFrame()
    df["BERT_Score"] = cal_bert_score(refs, hyps)
    return df


def run_bleurt(refs: List[str], hyps: List[str]) -> "pd.DataFrame":
    import pandas as pd
    from lm_base import cal_bleurt
    print("  Running BLEURT …")
    df = pd.DataFrame()
    df["BLEURT"] = cal_bleurt(refs, hyps)
    return df


def run_comet(refs: List[str], hyps: List[str]) -> "pd.DataFrame":
    import pandas as pd
    from lm_base import cal_comet
    print("  Running COMET …")
    df = pd.DataFrame()
    # COMET expects (src, mt, ref). For SLT there is no text source;
    # we pass refs as both src and ref (same convention as evaluation_metrics/lm_base.py).
    df["COMET"] = cal_comet(refs, hyps)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# SUMMARY PRINTER
# ═══════════════════════════════════════════════════════════════════════════════

def print_summary(df_stat, wer: float, df_ml=None) -> None:
    print("\n" + "=" * 60)
    print("  EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  WER       : {wer*100:.2f}%")
    if df_stat is not None:
        for col in df_stat.columns:
            print(f"  {col:<12}: {df_stat[col].mean():.4f}")
    if df_ml is not None:
        for col in df_ml.columns:
            print(f"  {col:<12}: {df_ml[col].mean():.4f}")
    print("=" * 60)


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate TransformerSLT")
    p.add_argument("--config",      required=True)
    p.add_argument("--checkpoint",  required=True)
    p.add_argument("--split",       default="test",
                   help="Dataset split to evaluate (train/dev/test)")
    p.add_argument("--output_dir",  required=True)
    p.add_argument("--eval_metrics_dir", default="evaluation_metrics",
                   help="Path to the evaluation_metrics project (see README; "
                        "holds statistic_base.py / lm_base.py + bert_score/bleurt/COMET)")
    p.add_argument("--beam_size",   type=int, default=1,
                   help="Beam size for decoding (1=greedy, >1=beam search)")
    p.add_argument("--batch_size",  type=int, default=None,
                   help="Override batch size for inference")
    p.add_argument("--device",      default=None, help="cuda/cpu (auto if omitted)")
    p.add_argument("--skip_bert",   action="store_true")
    p.add_argument("--skip_bleurt", action="store_true")
    p.add_argument("--skip_comet",  action="store_true")
    return p.parse_args()


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()
    cfg  = load_config(args.config)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Device ────────────────────────────────────────────────────────────────
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    # ── Vocab ──────────────────────────────────────────────────────────────────
    dcfg = cfg["data"]
    vocab_path = Path(dcfg.get("preprocessed_dir", "")) / "vocab.json"
    ckpt_vocab  = Path(cfg["training"]["checkpoint_dir"]) / "vocab.json"
    if vocab_path.exists():
        vocab = Vocabulary.load(str(vocab_path))
    elif ckpt_vocab.exists():
        vocab = Vocabulary.load(str(ckpt_vocab))
    else:
        raise FileNotFoundError(
            f"vocab.json not found at {vocab_path} or {ckpt_vocab}. "
            "Run preprocessing first."
        )
    print(f"  Vocabulary: {len(vocab)} tokens")

    # ── Dataset ────────────────────────────────────────────────────────────────
    batch_size = args.batch_size or dcfg.get("batch_size", 32)
    ds = TransformerSLTDataset(
        label_file=str(Path(dcfg["label_dir"]) / args.split / "labels.tsv"),
        preprocessed_dir=dcfg.get("preprocessed_dir"),
        video_path=dcfg.get("video_path"),
        vocab=vocab,
        max_frames=dcfg.get("max_frames", 128),
        max_label_len=dcfg.get("max_label_len", 128),
        sampling="uniform",
        features_dir=dcfg.get("features_dir"),
    )
    nw = dcfg.get("num_workers", 2)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(nw > 0),
        collate_fn=collate_fn,
    )
    print(f"  {args.split} samples: {len(ds)}")

    # ── Model ──────────────────────────────────────────────────────────────────
    mcfg = cfg["model"]
    feat_dim = mcfg.get("feat_dim")
    if feat_dim is None:
        info_p = Path(dcfg.get("preprocessed_dir", "")) / "preprocess_info.json"
        if info_p.exists():
            feat_dim = json.load(open(info_p))["feat_dim"]
        else:
            feat_dim = 2048

    model = TransformerSLT(
        vocab_size=len(vocab),
        feat_dim=feat_dim,
        d_model=mcfg.get("d_model", 256),
        nhead=mcfg.get("nhead", 8),
        num_encoder_layers=mcfg.get("num_encoder_layers", 1),
        num_decoder_layers=mcfg.get("num_decoder_layers", 1),
        dim_feedforward=mcfg.get("dim_feedforward", 1024),
        dropout=0.0,   # no dropout at eval
        max_src_len=dcfg.get("max_frames", 128),
        max_tgt_len=dcfg.get("max_label_len", 128),
    )
    state = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state["model"])
    model = model.to(device)
    print(f"  Loaded checkpoint: {args.checkpoint}")

    # ── Inference ─────────────────────────────────────────────────────────────
    print(f"\n  Running inference (beam_size={args.beam_size}) …")
    refs, hyps, sent_ids = run_inference(model, loader, vocab, device, args.beam_size)
    print(f"  Generated {len(hyps)} hypotheses")

    # Save raw outputs
    (output_dir / "refs.txt").write_text("\n".join(refs), encoding="utf-8")
    (output_dir / "hyps.txt").write_text("\n".join(hyps), encoding="utf-8")

    # ── WER ───────────────────────────────────────────────────────────────────
    wer = word_error_rate(refs, hyps)
    wer_path = output_dir / "wer.json"
    with open(wer_path, "w") as f:
        json.dump({"wer": wer, "wer_pct": wer * 100}, f, indent=2)
    print(f"  WER = {wer*100:.2f}%  → {wer_path}")

    # ── Statistic metrics (via evaluation_metrics) ─────────────────────────────
    eval_dir = Path(args.eval_metrics_dir)
    if not eval_dir.is_dir():
        print(f"\n  [WARN] eval_metrics_dir not found: {eval_dir}")
        print("         Skipping BLEU/chrF/ROUGE/METEOR/BERT-Score/BLEURT/COMET.")
        print_summary(None, wer)
        return

    sys.path.insert(0, str(eval_dir))

    import pandas as pd

    df_stat = run_statistic_metrics(refs, hyps)
    stat_path = output_dir / "statistic_scores.csv"
    df_stat.to_csv(stat_path, index=False)
    print(f"  Statistic scores → {stat_path}")

    # ── ML metrics ────────────────────────────────────────────────────────────
    ml_dfs = []

    if not args.skip_bert:
        try:
            df_bert = run_bert_score(refs, hyps)
            bert_path = output_dir / "ml_bert_scores.csv"
            df_bert.to_csv(bert_path, index=False)
            print(f"  BERTScore       → {bert_path}")
            ml_dfs.append(df_bert)
        except Exception as e:
            print(f"  [WARN] BERTScore failed: {e}")

    if not args.skip_bleurt:
        try:
            df_bleurt = run_bleurt(refs, hyps)
            bleurt_path = output_dir / "ml_bleurt_scores.csv"
            df_bleurt.to_csv(bleurt_path, index=False)
            print(f"  BLEURT          → {bleurt_path}")
            ml_dfs.append(df_bleurt)
        except Exception as e:
            print(f"  [WARN] BLEURT failed: {e}")

    if not args.skip_comet:
        try:
            df_comet = run_comet(refs, hyps)
            comet_path = output_dir / "ml_comet_scores.csv"
            df_comet.to_csv(comet_path, index=False)
            print(f"  COMET           → {comet_path}")
            ml_dfs.append(df_comet)
        except Exception as e:
            print(f"  [WARN] COMET failed: {e}")

    df_ml = None
    if ml_dfs:
        df_ml = pd.concat(ml_dfs, axis=1)
        ml_path = output_dir / "ml_scores.csv"
        df_ml.to_csv(ml_path, index=False)

    # ── Summary ───────────────────────────────────────────────────────────────
    print_summary(df_stat, wer, df_ml)

    # Save per-sentence combined CSV
    df_all = df_stat.copy()
    df_all["sent_id"] = sent_ids
    df_all["ref"]     = refs
    df_all["hyp"]     = hyps
    df_all["WER_tok"] = [
        word_error_rate([r], [h]) for r, h in zip(refs, hyps)
    ]
    if df_ml is not None:
        df_all = pd.concat([df_all.reset_index(drop=True),
                            df_ml.reset_index(drop=True)], axis=1)
    all_path = output_dir / "all_scores.csv"
    df_all.to_csv(all_path, index=False)
    print(f"\n  All scores      → {all_path}")


if __name__ == "__main__":
    main()
