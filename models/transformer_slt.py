"""
models/transformer_slt.py
TransformerSLT — vanilla Transformer encoder-decoder for Sign Language Translation.

NOTE ON NAMING
--------------
This is a *standard* Vaswani et al. (2017) Transformer (PyTorch ``nn.Transformer``),
NOT the bespoke architecture from the Signformer paper (EtaEnding/Signformer).
It only borrows that work's reference hyperparameters. The class was renamed from
``SignFormer`` to ``TransformerSLT`` to avoid implying architectural equivalence.

Architecture
------------
  1. Input projection   : (B, T, feat_dim) → (B, T, d_model)
  2. Positional encoding : sinusoidal, added to src and tgt
  3. Transformer encoder : stacks of multi-head self-attention + FFN
  4. Transformer decoder : stacks of self-attention + cross-attention + FFN
  5. Output head         : (B, L, d_model) → (B, L, vocab_size)

The model accepts pre-extracted CNN features (output of scripts/preprocess.py),
so no CNN backbone is embedded here.

Reference config (matching EtaEnding/Signformer's hyperparameters):
  d_model=256, nhead=8, ffn=1024, encoder_layers=1, decoder_layers=1
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


# ═══════════════════════════════════════════════════════════════════════════════
# POSITIONAL ENCODING
# ═══════════════════════════════════════════════════════════════════════════════

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 2048):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d_model)"""
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


# ═══════════════════════════════════════════════════════════════════════════════
# TRANSFORMER SLT MODEL
# ═══════════════════════════════════════════════════════════════════════════════

class TransformerSLT(nn.Module):
    """
    Parameters
    ----------
    vocab_size        : target vocabulary size (including special tokens)
    feat_dim          : dimension of pre-extracted CNN features
    d_model           : transformer hidden dimension
    nhead             : number of attention heads
    num_encoder_layers: transformer encoder depth
    num_decoder_layers: transformer decoder depth
    dim_feedforward   : FFN hidden size
    dropout           : dropout rate
    max_src_len       : maximum video sequence length (for positional encoding)
    max_tgt_len       : maximum translation sequence length
    pad_idx           : padding token index (masked in loss / decoding)
    """

    def __init__(
        self,
        vocab_size: int,
        feat_dim: int = 2048,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 1,
        num_decoder_layers: int = 1,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        max_src_len: int = 128,
        max_tgt_len: int = 128,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.d_model     = d_model
        self.max_tgt_len = max_tgt_len
        self.pad_idx     = pad_idx

        # ── Input projection ──────────────────────────────────────────────────
        self.src_proj = nn.Sequential(
            nn.Linear(feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

        # ── Positional encodings ──────────────────────────────────────────────
        self.src_pos = PositionalEncoding(d_model, dropout, max_len=max_src_len + 16)
        self.tgt_pos = PositionalEncoding(d_model, dropout, max_len=max_tgt_len + 16)

        # ── Target embedding ──────────────────────────────────────────────────
        self.tgt_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        nn.init.normal_(self.tgt_embed.weight, std=d_model ** -0.5)

        # ── Transformer ───────────────────────────────────────────────────────
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )

        # ── Output projection ─────────────────────────────────────────────────
        self.out_proj = nn.Linear(d_model, vocab_size, bias=False)
        # Weight tying: share embedding and output projection weights
        self.out_proj.weight = self.tgt_embed.weight

    # ── Forward (training / teacher-forced) ───────────────────────────────────

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        src : (B, T, feat_dim)   pre-extracted video features
        tgt : (B, L)             target token indices (teacher-forced, includes BOS)
        src_key_padding_mask : (B, T) bool — True where padded
        tgt_key_padding_mask : (B, L) bool — True where padded

        Returns
        -------
        logits : (B, L, vocab_size)
        """
        # Project video features → d_model
        src_emb = self.src_pos(self.src_proj(src))    # (B, T, d_model)

        # Embed target tokens
        tgt_emb = self.tgt_pos(
            self.tgt_embed(tgt) * math.sqrt(self.d_model)
        )                                             # (B, L, d_model)

        # Causal mask for autoregressive decoding
        L = tgt.size(1)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(
            L, device=src.device
        )

        out = self.transformer(
            src_emb, tgt_emb,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )   # (B, L, d_model)

        return self.out_proj(out)    # (B, L, vocab_size)

    # ── Greedy decoding ───────────────────────────────────────────────────────

    @torch.no_grad()
    def greedy_decode(
        self,
        src: torch.Tensor,
        bos_idx: int,
        eos_idx: int,
        max_len: Optional[int] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Greedy autoregressive decoding.

        Parameters
        ----------
        src     : (B, T, feat_dim)
        bos_idx : index of BOS token
        eos_idx : index of EOS token
        max_len : maximum output length (defaults to self.max_tgt_len)

        Returns
        -------
        ys : (B, decoded_len)  — includes BOS, excludes positions after EOS
        """
        if max_len is None:
            max_len = self.max_tgt_len

        B = src.size(0)
        device = src.device

        # Encode source once
        src_emb = self.src_pos(self.src_proj(src))
        memory  = self.transformer.encoder(
            src_emb,
            src_key_padding_mask=src_key_padding_mask,
        )   # (B, T, d_model)

        ys = torch.full((B, 1), bos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            tgt_emb = self.tgt_pos(
                self.tgt_embed(ys) * math.sqrt(self.d_model)
            )
            L = ys.size(1)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(L, device=device)

            out    = self.transformer.decoder(tgt_emb, memory, tgt_mask=tgt_mask)
            logits = self.out_proj(out[:, -1, :])          # (B, vocab_size)
            next_t = logits.argmax(dim=-1)                 # (B,)

            # Freeze finished sequences at EOS
            next_t = torch.where(finished, torch.full_like(next_t, eos_idx), next_t)
            ys = torch.cat([ys, next_t.unsqueeze(1)], dim=1)

            finished = finished | (next_t == eos_idx)
            if finished.all():
                break

        return ys   # (B, seq_len)

    # ── Beam search decoding ──────────────────────────────────────────────────

    @torch.no_grad()
    def beam_decode(
        self,
        src: torch.Tensor,
        bos_idx: int,
        eos_idx: int,
        beam_size: int = 4,
        max_len: Optional[int] = None,
        length_penalty: float = 1.0,
    ) -> torch.Tensor:
        """
        Beam search decoding (single sample, B=1 only).

        Returns best hypothesis as (1, seq_len) tensor.
        Falls back to greedy_decode for beam_size <= 1 or batch > 1.
        """
        if beam_size <= 1 or src.size(0) != 1:
            return self.greedy_decode(src, bos_idx, eos_idx, max_len)

        if max_len is None:
            max_len = self.max_tgt_len
        device = src.device

        src_emb = self.src_pos(self.src_proj(src))
        memory  = self.transformer.encoder(src_emb)     # (1, T, d_model)

        # Expand memory for beam_size candidates
        memory = memory.expand(beam_size, -1, -1)       # (beam, T, d_model)

        # Initialise beams: each is (tokens, log_prob)
        seqs     = torch.full((beam_size, 1), bos_idx, dtype=torch.long, device=device)
        scores   = torch.zeros(beam_size, device=device)
        complete = []   # list of (score, tensor)

        for step in range(max_len - 1):
            tgt_emb = self.tgt_pos(
                self.tgt_embed(seqs) * math.sqrt(self.d_model)
            )
            L = seqs.size(1)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(L, device=device)
            out    = self.transformer.decoder(tgt_emb, memory, tgt_mask=tgt_mask)
            logits = self.out_proj(out[:, -1, :])              # (beam, V)
            log_p  = torch.log_softmax(logits, dim=-1)        # (beam, V)
            V      = log_p.size(-1)

            # Expand scores
            cand_scores = scores.unsqueeze(1) + log_p          # (beam, V)
            cand_flat   = cand_scores.view(-1)                  # (beam*V,)
            topk_scores, topk_idx = cand_flat.topk(beam_size)

            beam_idx  = topk_idx // V
            token_idx = topk_idx %  V

            new_seqs   = torch.cat([seqs[beam_idx], token_idx.unsqueeze(1)], dim=1)
            new_scores = topk_scores

            # Collect completed beams
            alive_mask   = token_idx != eos_idx
            seqs   = new_seqs[alive_mask]
            scores = new_scores[alive_mask]
            for i in (~alive_mask).nonzero(as_tuple=False).squeeze(1):
                lp = new_scores[i].item() / (new_seqs[i].size(0) ** length_penalty)
                complete.append((lp, new_seqs[i]))

            if seqs.size(0) == 0 or len(complete) >= beam_size:
                break

        if not complete:
            complete = [(scores[0].item(), seqs[0])]

        best = max(complete, key=lambda x: x[0])[1]
        return best.unsqueeze(0)    # (1, seq_len)

    # ── Parameter count ───────────────────────────────────────────────────────

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# Backward-compatibility alias. The model used to be named ``SignFormer``; it is a
# vanilla Transformer, so it was renamed to ``TransformerSLT``. Keep this alias so
# older imports / pickled references keep working. Prefer ``TransformerSLT``.
SignFormer = TransformerSLT
