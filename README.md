# JSLT — Japanese Sign Language Translation with LLM Sentence Augmentation

Source code for a Japanese Sign Language Translation (SLT) system that translates
signing video into Japanese text, together with an **LLM-based target-sentence
augmentation** study. The translator is a vanilla PyTorch Transformer
encoder–decoder operating on per-frame CNN features; augmentation paraphrases the
target sentences with several open LLMs (Llama-8B, Qwen-8B, Gemma-9B, and their
union "ALLMs") to enlarge the training corpus.

> This is a **light, code-only release**. Datasets, extracted features, trained
> checkpoints, experiment outputs, and the third-party evaluation-metric
> libraries are **not** included — see [Data & artifacts](#data--artifacts).

## Architecture

A standard `nn.Transformer` encoder–decoder (it borrows hyper-parameters from the
Signformer work but is **not** the bespoke Signformer architecture):

| Hyper-parameter | Value |
|---|---|
| Input features | ResNet-50, 2048-dim per frame (configurable backbone) |
| `d_model` | 256 |
| Heads | 8 |
| Encoder / decoder layers | 1 (depth ablation: 1 / 3 / 6) |
| Feed-forward dim | 1024 |
| Max frames | 128 (uniform temporal sampling) |

Greedy and beam-search decoding are both supported (`--beam_size`).

## Repository layout

```
configs/            experiment configs (YAML)
  transformer_slt_config.yaml   template / example only
  01..06/                       numbered experiment sets (see below)
data/
  dataset.py        TransformerSLTDataset (reads 4-col TSV + .npy features)
models/
  transformer_slt.py            TransformerSLT model (+ SignFormer alias)
utils/
  vocab.py          whitespace vocab over pre-tokenized targets
  metrics.py        training-time WER
scripts/
  preprocess.py     extract CNN features from frames/videos -> .npy
  train.py          training loop (--seed, --checkpoint_dir, --ckpt_metric)
  evaluate.py       full metric suite (delegates to evaluation_metrics)
  aggregate_seeds.py            mean ± std across seeds
  make_video_split.py           build a video-disjoint (leakage-free) split
  make_augmented_split.py       expand a split with LLM paraphrases
  export_release.py             reproducibility bundle (video/sent IDs + aug)
  create_sample_data.py         tiny synthetic sample for smoke-testing
install.cmd         Windows conda environment setup
environment.yml     conda environment
requirements.txt    pip requirements
*.sh / *.ps1        batch run scripts (seeds, depth ablation, core matrix)
```

### Config sets

All configs use the leakage-free, video-disjoint split and share the same
architecture. They are grouped by language × **checkpoint-selection strategy**:

| Group | Language | Validation strategy | Contents |
|---|---|---|---|
| `configs/japanese_v1/` | JSL | **V1** — select on the original dev (`filtered`) | `baseline`, `aug_{Llama8B,Qwen8B,Gemma9B,ALLMs}`, `ft_{…}` |
| `configs/japanese_v2/` | JSL | **V2** — select on the augmented dev (`filetered_in_dev`) | `baseline`, `aug_{…}`, `ft_{…}` |
| `configs/polish_v1/` | Polish | **V1** — select on the original dev | `baseline`, `aug_{Llama8B,Qwen8B,Gemma9B}`, `ft_{…}` |
| `configs/depth_ablation/` | JSL | — | `baseline_L{1,3,6}` (encoder/decoder depth) |

Within a group: `baseline` = no augmentation (validation-strategy-independent,
so identical across V1/V2); `aug_<LLM>` = augmentation regime (100 ep, lr 4e-4);
`ft_<LLM>` = fine-tuning regime (30 ep, lr 5e-5) — resume the final-epoch
augmentation checkpoint via `train.py --resume`. V1 and V2 differ only in which
dev set selects the *best* checkpoint; the final-epoch (latest) checkpoint is
identical, so the paper's main results are the same under either.

## Setup

Requires Python 3.11, a CUDA-capable GPU (adjust `CUDA_TAG` in `install.cmd` for
your CUDA version), and conda.

```bat
:: Windows (creates the conda env, installs Torch + deps + local metric libs)
install.cmd
```

Or manually:

```bash
conda env create -f environment.yml
conda activate transformer_slt
pip install -r requirements.txt
```

The model-based metrics (BERTScore, BLEURT, COMET) are provided by a separate
**`evaluation_metrics`** project that wraps `statistic_base.py` / `lm_base.py`
and the `bert_score`, `bleurt`, and `COMET` libraries. Place that checkout where
`evaluate.py --eval_metrics_dir` (default `evaluation_metrics`) and `install.cmd`
(`EVAL_DIR`) can find it, or pass the path explicitly.

## Reproducibility release

Everything needed to reconstruct the exact data — **video IDs** (Japanese +
Polish, per split), the **manual usability labels** (paper Table 2) and their
criteria, per-sentence timing, and the **augmented target sentences** — ships in
[`release/`](release/README.md). The full download → frames → features → train →
evaluate pipeline is documented in [`REPRODUCE.md`](REPRODUCE.md), with a
one-command synthetic smoke test (`python tests/smoke_pipeline.py`).

## Data & artifacts

The following are **not** redistributed in this repo (excluded via `.gitignore`):

- **Raw videos / frames** — from the *YouTube-SL-25* JSL & PSL subsets;
  redistribution is restricted. Reconstruct them from the released video IDs
  with `scripts/download_videos.py` + `scripts/extract_frames.py` (see
  [`REPRODUCE.md`](REPRODUCE.md)).
- **Extracted features** (`*.npy`), **checkpoints** (`*.pt`), **results**, and
  the third-party metric libraries.

Expected local layout once you provide the data (relative to the repo root; all
paths are configurable in the YAML files):

```
data/labels/<LLM>/<filter>/{train,dev,test}/...   label TSVs (sentence-level split)
data/labels_vsplit/japanese/<LLM>/...             video-disjoint split
data/output/japanese/                             source videos / frame folders
data/preprocessed/.../features/resnet50/          extracted .npy features
```

**Label TSV** is tab-separated with 4 columns:

```
sent_id <TAB> video_id <TAB> sentence <TAB> tokenized_sentences
```

`sentence` is the human-readable evaluation reference; `tokenized_sentences`
(space-separated tokens) drives vocab building and training; `video_id` is the
stem of the video file or frame folder.

## Pipeline

```bash
# 1. Extract per-frame CNN features
python scripts/preprocess.py \
    --data_root  data/labels/baseline/filtered \
    --video_path data/output/japanese \
    --output_dir data/preprocessed/japanese \
    --backbone   resnet50 \
    --num_worker 4 \
    --folder_key sent_id

# 2. Train
python scripts/train.py --config configs/japanese_v2/baseline.yaml \
    --seed 42 --checkpoint_dir checkpoints/japanese_v2/baseline/seed42 --ckpt_metric wer

# 3. Evaluate (BLEU, chrF/chrF++, ROUGE, METEOR, BERTScore, BLEURT, COMET, WER)
python scripts/evaluate.py \
    --config     configs/japanese_v2/baseline.yaml \
    --checkpoint checkpoints/japanese_v2/baseline/seed42/best.pt \
    --output_dir results/japanese_v2/baseline/seed42 \
    --beam_size  4
```

### Multi-seed runs

```bash
bash run_seeds.sh                 # train + eval across seeds
python scripts/aggregate_seeds.py results/.../seed42 results/.../seed123 results/.../seed2024
```

`run_clean_core.ps1` / `run_v5*.ps1` reproduce the clean-split core matrix and the
depth ablation end-to-end (train → eval best & latest → aggregate).

## Notes

- `configs/transformer_slt_config.yaml` is a **template only** — use the numbered
  configs for real experiments.
- The `make_video_split.py` tooling exists because the original sentence-level
  shuffle leaks videos across train/dev/test (features are per-video); the
  `*_vsplit` / clean configs use a **video-disjoint** split instead.

## License

See [LICENSE](LICENSE).
