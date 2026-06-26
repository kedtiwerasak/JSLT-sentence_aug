"""
scripts/aggregate_seeds.py
Aggregate evaluation across multiple seed runs -> mean +/- std per metric.

Addresses reviewer point #2 (report results over several seeds with std).

Usage
-----
  python scripts/aggregate_seeds.py results/clean/02fil_Qwen8B/seed42 \
                                     results/clean/02fil_Qwen8B/seed123 \
                                     results/clean/02fil_Qwen8B/seed2024

Each directory must contain all_scores.csv (per-sentence) and optionally wer.json.
Prints a table and writes seed_summary.csv next to the first directory's parent.
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

# paper metric -> all_scores.csv column
METRICS = [("BLEU", "BLEU"), ("chrF++", "chrF++"), ("ROUGE-L", "rougeL_F1"),
           ("METEOR", "METEOR"), ("BERTScore", "BERT_Score"),
           ("BLEURT", "BLEURT"), ("COMET", "COMET")]


def corpus_means(d: Path) -> dict:
    rows = list(csv.DictReader(open(d / "all_scores.csv", encoding="utf-8")))
    out = {}
    for label, col in METRICS:
        vals = [float(r[col]) for r in rows if r.get(col) not in (None, "", "nan", "NaN")]
        out[label] = statistics.mean(vals) if vals else float("nan")
    wj = d / "wer.json"
    if wj.exists():
        out["WER"] = json.load(open(wj)).get("wer_pct", float("nan"))
    return out


def main(dirs):
    dirs = [Path(d) for d in dirs]
    per_seed = {d.name: corpus_means(d) for d in dirs}
    labels = [l for l, _ in METRICS] + (["WER"] if any("WER" in v for v in per_seed.values()) else [])

    print(f"{'seed_dir':<24}" + "".join(f"{l:>11}" for l in labels))
    for name, m in per_seed.items():
        print(f"{name:<24}" + "".join(f"{m.get(l, float('nan')):>11.4f}" for l in labels))

    print("-" * (24 + 11 * len(labels)))
    summary = {}
    line_mean, line_std = f"{'mean':<24}", f"{'std':<24}"
    for l in labels:
        xs = [per_seed[n][l] for n in per_seed if l in per_seed[n]]
        mu = statistics.mean(xs)
        sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
        summary[l] = (mu, sd)
        line_mean += f"{mu:>11.4f}"
        line_std  += f"{sd:>11.4f}"
    print(line_mean)
    print(line_std)

    print("\nreport-ready (mean +/- std):")
    for l in labels:
        mu, sd = summary[l]
        print(f"  {l:<10} {mu:.2f} +/- {sd:.2f}" if l in ("BLEU", "chrF++", "ROUGE-L", "METEOR", "WER")
              else f"  {l:<10} {mu:.4f} +/- {sd:.4f}")

    out = dirs[0].parent / "seed_summary.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "mean", "std", "n_seeds"])
        for l in labels:
            mu, sd = summary[l]
            w.writerow([l, f"{mu:.6f}", f"{sd:.6f}", len(per_seed)])
    print(f"\nWrote -> {out}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python scripts/aggregate_seeds.py <seed_dir1> <seed_dir2> ...")
    main(sys.argv[1:])
