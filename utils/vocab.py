"""
utils/vocab.py
Vocabulary for TransformerSLT.

Designed for pre-tokenized input: the `tokenized_sentences` column in
labels.tsv is already space-separated, so encode/decode split on whitespace
rather than applying regex word boundaries.
"""

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

PAD_IDX = 0
BOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3


class Vocabulary:
    """Word-level vocabulary built from pre-tokenized sentences."""

    def __init__(self) -> None:
        self.word2idx: Dict[str, int] = {
            PAD_TOKEN: PAD_IDX,
            BOS_TOKEN: BOS_IDX,
            EOS_TOKEN: EOS_IDX,
            UNK_TOKEN: UNK_IDX,
        }
        self.idx2word: Dict[int, str] = {v: k for k, v in self.word2idx.items()}

    # ── Build ──────────────────────────────────────────────────────────────────

    def build_from_tokenized(
        self,
        tokenized_sentences: List[str],
        min_freq: int = 1,
    ) -> None:
        """Build vocabulary from pre-tokenized sentences (space-separated tokens)."""
        counter: Counter = Counter()
        for sent in tokenized_sentences:
            counter.update(sent.strip().split())
        for token, freq in sorted(counter.items()):
            if freq >= min_freq and token not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[token] = idx
                self.idx2word[idx] = token

    # ── Encode / Decode ────────────────────────────────────────────────────────

    def encode(self, tokenized_sentence: str, add_special: bool = True) -> List[int]:
        """Encode a pre-tokenized (space-separated) sentence to token indices."""
        tokens = tokenized_sentence.strip().split()
        ids = [self.word2idx.get(t, UNK_IDX) for t in tokens]
        if add_special:
            ids = [BOS_IDX] + ids + [EOS_IDX]
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        """Decode token indices back to a space-separated string."""
        special = {PAD_IDX, BOS_IDX, EOS_IDX, UNK_IDX} if skip_special else set()
        words = [
            self.idx2word[i]
            for i in ids
            if i not in special and i in self.idx2word
        ]
        return " ".join(words)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.word2idx, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "Vocabulary":
        vocab = cls()
        with open(path, "r", encoding="utf-8") as f:
            vocab.word2idx = json.load(f)
        vocab.idx2word = {int(v): k for k, v in vocab.word2idx.items()}
        return vocab

    # ── Helpers ────────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.word2idx)

    @property
    def pad_idx(self) -> int:
        return PAD_IDX

    @property
    def bos_idx(self) -> int:
        return BOS_IDX

    @property
    def eos_idx(self) -> int:
        return EOS_IDX
