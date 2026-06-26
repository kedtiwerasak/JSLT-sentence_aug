"""
utils/metrics.py
Word Error Rate for TransformerSLT training-time evaluation.

Full evaluation suite (BLEU, chrF, ROUGE, METEOR, BERT-Score, BLEURT,
COMET) lives in scripts/evaluate.py and delegates to the external
evaluation_metrics package (see README).
"""

from typing import List


def _edit_distance(ref: List[str], hyp: List[str]) -> int:
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[:]
        dp[0] = i
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[j] = prev[j - 1]
            else:
                dp[j] = 1 + min(prev[j - 1], prev[j], dp[j - 1])
    return dp[m]


def word_error_rate(references: List[str], hypotheses: List[str]) -> float:
    """Corpus-level WER (lower is better). Operates on whitespace-tokenized strings."""
    total_errors = 0
    total_words = 0
    for ref, hyp in zip(references, hypotheses):
        ref_tok = ref.strip().split()
        hyp_tok = hyp.strip().split()
        total_errors += _edit_distance(ref_tok, hyp_tok)
        total_words += max(len(ref_tok), 1)
    return total_errors / max(total_words, 1)
