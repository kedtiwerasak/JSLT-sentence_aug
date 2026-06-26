"""
scripts/train.py
================
Train TransformerSLT for Sign Language Translation.

Run preprocessing first:
  python scripts/preprocess.py --data_root ... --video_path ... --output_dir ...

Then train:
  python scripts/train.py --config configs/transformer_slt_config.yaml

Resume from checkpoint:
  python scripts/train.py --config configs/transformer_slt_config.yaml --resume checkpoints/latest.pt

Evaluate only (no training):
  python scripts/train.py --config configs/transformer_slt_config.yaml \\
      --resume checkpoints/best.pt --eval_only
"""

from __future__ import annotations

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # fix OpenMP/shm.dll conflict on Windows

import argparse
import gc
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
from data.dataset import TransformerSLTDataset, collate_fn, read_labels_tsv
from models.transformer_slt import TransformerSLT
from utils.vocab import Vocabulary
from utils.metrics import word_error_rate


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Seed python / numpy / torch (+CUDA) for reproducible runs across seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Make cuDNN deterministic where possible (slightly slower, reproducible).
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ═══════════════════════════════════════════════════════════════════════════════
# DATASET BUILDERS
# ═══════════════════════════════════════════════════════════════════════════════

def build_vocab(cfg: Dict) -> Vocabulary:
    """Build or load vocabulary from the training split."""
    dcfg = cfg["data"]
    vocab_path = Path(dcfg["preprocessed_dir"]) / "vocab.json"
    if vocab_path.exists():
        vocab = Vocabulary.load(str(vocab_path))
        print(f"  Loaded vocab ({len(vocab)} tokens) from {vocab_path}")
        return vocab

    # Build from training TSV
    train_tsv = Path(dcfg["label_dir"]) / "train" / "labels.tsv"
    rows = read_labels_tsv(train_tsv)
    vocab = Vocabulary()
    vocab.build_from_tokenized([r["tokenized"] for r in rows],
                                min_freq=dcfg.get("min_freq", 1))
    print(f"  Built vocab ({len(vocab)} tokens) from {train_tsv}")
    return vocab


def build_dataset(cfg: Dict, split: str, vocab: Vocabulary) -> TransformerSLTDataset:
    dcfg = cfg["data"]
    return TransformerSLTDataset(
        label_file=str(Path(dcfg["label_dir"]) / split / "labels.tsv"),
        preprocessed_dir=dcfg.get("preprocessed_dir"),
        video_path=dcfg.get("video_path"),
        vocab=vocab,
        max_frames=dcfg.get("max_frames", 128),
        max_label_len=dcfg.get("max_label_len", 128),
        sampling=dcfg.get("sampling", "uniform"),
        resize=tuple(dcfg.get("resize", [224, 224])),
        features_dir=dcfg.get("features_dir"),
    )


def build_loader(cfg: Dict, ds: TransformerSLTDataset, shuffle: bool) -> DataLoader:
    dcfg = cfg["data"]
    nw = dcfg.get("num_workers", 2)
    return DataLoader(
        ds,
        batch_size=dcfg.get("batch_size", 32),
        shuffle=shuffle,
        num_workers=nw,
        pin_memory=dcfg.get("pin_memory", True) and torch.cuda.is_available(),
        persistent_workers=(nw > 0),   # keep workers alive across epochs (Windows speedup)
        collate_fn=collate_fn,
        drop_last=shuffle,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL BUILDER
# ═══════════════════════════════════════════════════════════════════════════════

def build_model(cfg: Dict, vocab_size: int) -> TransformerSLT:
    mcfg = cfg["model"]
    dcfg = cfg["data"]

    # Auto-detect feat_dim from preprocess_info.json if not in config
    feat_dim = mcfg.get("feat_dim")
    if feat_dim is None:
        info_path = Path(dcfg.get("preprocessed_dir", "")) / "preprocess_info.json"
        if info_path.exists():
            with open(info_path) as f:
                feat_dim = json.load(f)["feat_dim"]
            print(f"  feat_dim={feat_dim} (auto-detected from {info_path})")
        else:
            feat_dim = 2048
            print(f"  feat_dim={feat_dim} (default)")

    return TransformerSLT(
        vocab_size=vocab_size,
        feat_dim=feat_dim,
        d_model=mcfg.get("d_model", 256),
        nhead=mcfg.get("nhead", 8),
        num_encoder_layers=mcfg.get("num_encoder_layers", 1),
        num_decoder_layers=mcfg.get("num_decoder_layers", 1),
        dim_feedforward=mcfg.get("dim_feedforward", 1024),
        dropout=mcfg.get("dropout", 0.1),
        max_src_len=dcfg.get("max_frames", 128),
        max_tgt_len=dcfg.get("max_label_len", 128),
        pad_idx=0,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# LABEL-SMOOTHED CROSS-ENTROPY
# ═══════════════════════════════════════════════════════════════════════════════

class LabelSmoothingCE(nn.Module):
    def __init__(self, vocab_size: int, pad_idx: int, smoothing: float = 0.1):
        super().__init__()
        self.pad_idx   = pad_idx
        self.smoothing = smoothing
        self.V         = vocab_size
        self.criterion = nn.KLDivLoss(reduction="sum")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """logits: (B, L, V)   targets: (B, L)"""
        B, L, V   = logits.shape
        log_p     = torch.log_softmax(logits.reshape(-1, V), dim=-1)
        tgt_flat  = targets.reshape(-1)
        with torch.no_grad():
            smooth = torch.full_like(log_p, self.smoothing / max(V - 1, 1))
            smooth.scatter_(1, tgt_flat.unsqueeze(1), 1.0 - self.smoothing)
            smooth[tgt_flat == self.pad_idx] = 0.0
        non_pad = (tgt_flat != self.pad_idx).sum().item()
        return self.criterion(log_p, smooth) / max(non_pad, 1)


# ═══════════════════════════════════════════════════════════════════════════════
# LR SCHEDULER
# ═══════════════════════════════════════════════════════════════════════════════

class WarmupCosineScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_steps: int, total_steps: int, min_lr: float = 1e-6):
        self.warmup_steps = warmup_steps
        self.total_steps  = total_steps
        self.min_lr       = min_lr
        super().__init__(optimizer)

    def get_lr(self):
        step = self.last_epoch
        if step < self.warmup_steps:
            factor = step / max(self.warmup_steps, 1)
        else:
            progress = (step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)
            factor   = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [max(base * factor, self.min_lr) for base in self.base_lrs]


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINER
# ═══════════════════════════════════════════════════════════════════════════════

class Trainer:
    def __init__(
        self,
        model: TransformerSLT,
        vocab: Vocabulary,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: Dict,
        device: torch.device,
    ):
        self.model   = model.to(device)
        self.vocab   = vocab
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.device  = device
        tcfg = cfg["training"]
        self.epochs    = tcfg.get("epochs", 50)
        self.grad_clip = tcfg.get("grad_clip", 1.0)
        self.log_interval = tcfg.get("log_interval", 50)
        self.accum = max(1, tcfg.get("accumulate_grad_batches", 1))
        self.ckpt_dir = Path(tcfg["checkpoint_dir"])
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.use_amp = tcfg.get("use_amp", True) and device.type == "cuda"
        self.scaler  = torch.amp.GradScaler("cuda") if self.use_amp else None

        self.criterion = LabelSmoothingCE(
            len(vocab), vocab.pad_idx,
            smoothing=tcfg.get("label_smoothing", 0.1),
        ).to(device)

        total_steps = self.epochs * (len(train_loader) // self.accum)
        self.optimizer = AdamW(
            model.parameters(),
            lr=tcfg.get("lr", 4e-4),
            weight_decay=tcfg.get("weight_decay", 1e-4),
        )
        self.scheduler = WarmupCosineScheduler(
            self.optimizer,
            warmup_steps=tcfg.get("warmup_steps", 500),
            total_steps=total_steps,
        )

        self.ckpt_metric = tcfg.get("ckpt_metric", "wer")   # "wer" | "combined"
        self.best_score  = float("inf")   # lower = better for both modes
        self.logger      = self._setup_logger()

    def _setup_logger(self) -> logging.Logger:
        log_path = self.ckpt_dir / "train.log"
        logger   = logging.getLogger(f"transformer_slt.{self.ckpt_dir.name}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if not logger.handlers:
            fmt = logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S")
            fh  = logging.FileHandler(str(log_path), mode="a", encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
            ch  = logging.StreamHandler()
            ch.setFormatter(fmt)
            logger.addHandler(ch)
        return logger

    def _autocast(self):
        if self.use_amp:
            return torch.amp.autocast("cuda")
        return torch.amp.autocast(self.device.type, enabled=False)

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = valid = 0
        t0 = time.time()
        self.optimizer.zero_grad()

        for step, batch in enumerate(self.train_loader):
            try:
                src   = batch["features"].to(self.device, non_blocking=True)
                label = batch["label"].to(self.device, non_blocking=True)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    _oom(self.device)
                    continue
                raise

            tgt_in  = label[:, :-1]
            tgt_out = label[:, 1:]

            try:
                with self._autocast():
                    logits = self.model(src, tgt_in)
                    loss   = self.criterion(logits, tgt_out) / self.accum
                if self.scaler:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    _oom(self.device)
                    self.optimizer.zero_grad()
                    continue
                raise

            if (step + 1) % self.accum == 0:
                if self.scaler:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.optimizer.step()
                self.optimizer.zero_grad()
                self.scheduler.step()

            total_loss += loss.item() * self.accum
            valid += 1

            if (step + 1) % self.log_interval == 0:
                avg = total_loss / valid
                lr  = self.scheduler.get_last_lr()[0]
                self.logger.info(
                    f"[E{epoch+1}|S{step+1}/{len(self.train_loader)}] "
                    f"loss={avg:.4f}  lr={lr:.2e}  t={time.time()-t0:.0f}s"
                )
        return total_loss / max(valid, 1)

    @torch.no_grad()
    def _evaluate(self, epoch: int) -> Dict:
        self.model.eval()
        refs, hyps = [], []
        total_loss = valid = 0

        for batch in self.val_loader:
            try:
                src   = batch["features"].to(self.device, non_blocking=True)
                label = batch["label"].to(self.device, non_blocking=True)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    _oom(self.device)
                    continue
                raise

            tgt_in  = label[:, :-1]
            tgt_out = label[:, 1:]
            with self._autocast():
                logits = self.model(src, tgt_in)
                loss   = self.criterion(logits, tgt_out)
            total_loss += loss.item()
            valid += 1

            preds = self.model.greedy_decode(src, self.vocab.bos_idx, self.vocab.eos_idx)
            for i in range(label.size(0)):
                refs.append(self.vocab.decode(label[i].tolist()))
                hyps.append(self.vocab.decode(preds[i].tolist()) if i < preds.size(0) else "")

        wer      = word_error_rate(refs, hyps)
        val_loss = total_loss / max(valid, 1)
        metrics  = {"wer": wer, "val_loss": val_loss}

        if self.ckpt_metric == "combined":
            bleu4       = self._calc_bleu(refs, hyps)
            bert_f1     = self._calc_bert(refs, hyps)
            # Combined score: lower is better.
            # Normalise BERTScore F1 and BLEU-4 so they subtract from WER.
            # Weight: WER 50%, (1-BERTScore) 30%, (1-BLEU4) 20%
            combined    = 0.5 * wer + 0.3 * (1.0 - bert_f1) + 0.2 * (1.0 - bleu4)
            metrics.update({"bleu4": bleu4, "bert_f1": bert_f1, "combined": combined})
            self.logger.info(
                f"[Val E{epoch+1}]  loss={val_loss:.4f}  WER={wer:.4f}  "
                f"BLEU4={bleu4:.4f}  BERTScore={bert_f1:.4f}  combined={combined:.4f}"
            )
        else:
            self.logger.info(f"[Val E{epoch+1}]  loss={val_loss:.4f}  WER={wer:.4f}")

        for ref, hyp in list(zip(refs, hyps))[:3]:
            self.logger.info(f"  REF: {ref}")
            self.logger.info(f"  HYP: {hyp}")
        return metrics

    @staticmethod
    def _calc_bleu(refs: List[str], hyps: List[str]) -> float:
        try:
            from sacrebleu.metrics import BLEU
            scorer = BLEU(effective_order=True)
            return scorer.corpus_score(hyps, [refs]).score / 100.0
        except Exception:
            return 0.0

    @staticmethod
    def _calc_bert(refs: List[str], hyps: List[str]) -> float:
        try:
            from bert_score import score as bert_score
            _, _, F1 = bert_score(hyps, refs, lang="en", verbose=False)
            return float(F1.mean())
        except Exception:
            return 0.0

    def _save(self, epoch: int, metrics: Dict, tag: str) -> None:
        torch.save({
            "epoch":   epoch,
            "model":   self.model.state_dict(),
            "optim":   self.optimizer.state_dict(),
            "metrics": metrics,
        }, self.ckpt_dir / f"{tag}.pt")
        self.logger.info(f"  Saved → {self.ckpt_dir}/{tag}.pt")

    def train(self) -> None:
        for epoch in range(self.epochs):
            self.logger.info("=" * 60)
            self.logger.info(f"  Epoch {epoch+1}/{self.epochs}")
            self.logger.info("=" * 60)
            train_loss = self._train_epoch(epoch)
            metrics    = self._evaluate(epoch)
            metrics["train_loss"] = train_loss
            self._save(epoch, metrics, "latest")
            score = metrics.get("combined", metrics["wer"])
            if score < self.best_score:
                self.best_score = score
                self._save(epoch, metrics, "best")
                if self.ckpt_metric == "combined":
                    self.logger.info(
                        f"  ★ New best  combined={score:.4f}  "
                        f"(WER={metrics['wer']:.4f}  BLEU4={metrics['bleu4']:.4f}  "
                        f"BERTScore={metrics['bert_f1']:.4f})"
                    )
                else:
                    self.logger.info(f"  ★ New best WER = {score:.4f}")


def _oom(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    gc.collect()


# ═══════════════════════════════════════════════════════════════════════════════
# TEST EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate_test(model: TransformerSLT, loader: DataLoader, vocab: Vocabulary, device):
    model.eval()
    refs, hyps = [], []
    for batch in loader:
        src   = batch["features"].to(device)
        label = batch["label"]
        preds = model.greedy_decode(src, vocab.bos_idx, vocab.eos_idx)
        for i in range(label.size(0)):
            refs.append(vocab.decode(label[i].tolist()))
            hyps.append(vocab.decode(preds[i].tolist()) if i < preds.size(0) else "")
    wer = word_error_rate(refs, hyps)
    print(f"\n{'='*50}\nTEST  WER={wer:.4f}\n{'='*50}")
    for ref, hyp in list(zip(refs, hyps))[:5]:
        print(f"  REF: {ref}\n  HYP: {hyp}\n")
    return refs, hyps


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="Train TransformerSLT")
    p.add_argument("--config",    required=True, help="Path to YAML config")
    p.add_argument("--resume",    default=None,  help="Checkpoint to resume from")
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--device",    default=None,
                   help="cuda/cpu (auto-detect if omitted)")
    p.add_argument("--ckpt_metric", default=None,
                   choices=["wer", "combined"],
                   help="Checkpoint selection metric: 'wer' (default) or "
                        "'combined' (WER + BLEU-4 + BERTScore). "
                        "Overrides training.ckpt_metric in config.")
    p.add_argument("--seed", type=int, default=None,
                   help="Random seed (overrides training.seed; default 42). "
                        "Use distinct seeds + --checkpoint_dir for multi-seed runs.")
    p.add_argument("--checkpoint_dir", default=None,
                   help="Override training.checkpoint_dir (e.g. to isolate per-seed runs).")
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = load_config(args.config)

    # CLI --ckpt_metric overrides config value
    if args.ckpt_metric is not None:
        cfg["training"]["ckpt_metric"] = args.ckpt_metric

    # CLI --checkpoint_dir overrides config value (per-seed isolation)
    if args.checkpoint_dir is not None:
        cfg["training"]["checkpoint_dir"] = args.checkpoint_dir

    # Reproducibility: CLI --seed > config training.seed > 42
    seed = args.seed if args.seed is not None else cfg.get("training", {}).get("seed", 42)
    set_seed(seed)
    print(f"  Seed: {seed}")

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    # ── Vocab ──────────────────────────────────────────────────────────────────
    vocab = build_vocab(cfg)

    # ── Datasets ───────────────────────────────────────────────────────────────
    train_ds = build_dataset(cfg, "train", vocab)
    val_ds   = build_dataset(cfg, "dev",   vocab)
    test_ds  = build_dataset(cfg, "test",  vocab)
    print(f"  Train={len(train_ds)}  Val={len(val_ds)}  Test={len(test_ds)}")

    train_loader = build_loader(cfg, train_ds, shuffle=True)
    val_loader   = build_loader(cfg, val_ds,   shuffle=False)
    test_loader  = build_loader(cfg, test_ds,  shuffle=False)

    # ── Model ──────────────────────────────────────────────────────────────────
    model = build_model(cfg, len(vocab))
    print(f"  Parameters: {model.num_params():,}")

    # ── Checkpoint ────────────────────────────────────────────────────────────
    ckpt_dir = Path(cfg["training"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vocab.save(str(ckpt_dir / "vocab.json"))

    if args.resume:
        state = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(state["model"])
        print(f"  Resumed from {args.resume}")

    # ── Eval only ─────────────────────────────────────────────────────────────
    if args.eval_only:
        evaluate_test(model.to(device), test_loader, vocab, device)
        return

    # ── Train ─────────────────────────────────────────────────────────────────
    Trainer(model, vocab, train_loader, val_loader, cfg, device).train()

    # ── Test ──────────────────────────────────────────────────────────────────
    best_ckpt = ckpt_dir / "best.pt"
    if best_ckpt.exists():
        model.load_state_dict(torch.load(str(best_ckpt), map_location="cpu")["model"])
    evaluate_test(model.to(device), test_loader, vocab, device)


if __name__ == "__main__":
    main()
