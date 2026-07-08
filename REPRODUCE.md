# Reproducing the paper end-to-end

This walks from the released **video IDs** all the way to **evaluation scores**,
for both Japanese and Polish Sign Language. Every artifact needed to reconstruct
the data (video IDs, usability labels, per-sentence timing, original + augmented
target sentences) ships in [`release/`](release/README.md); only the raw YouTube
videos and the extracted features/checkpoints are not redistributed.

```
video IDs ──▶ download_videos.py ──▶ extract_frames.py ──▶ preprocess.py ──▶ train.py ──▶ evaluate.py
(release/)      raw_videos/           frame folders         ResNet-50 .npy    checkpoint    scores
                                                            features
                          make_augmented_split.py ─┐
             release baseline labels ──────────────┴─▶ augmented labels (train input)
```

## 0. Environment

```bash
conda env create -f environment.yml      # or: pip install -r requirements.txt
conda activate transformer_slt
pip install yt-dlp                        # for downloading source videos
```

The evaluation metrics (BLEU-4/chrF++/ROUGE-L/METEOR + BERTScore/BLEURT/COMET)
come from the companion `evaluation_metrics` project; pass its path to
`evaluate.py --eval_metrics_dir` (see that project's README).

## 1. Download the source videos (by ID)

```bash
python scripts/download_videos.py \
    --video_ids release/japanese/video_ids_train.txt \
                release/japanese/video_ids_dev.txt \
                release/japanese/video_ids_test.txt \
    --output_dir raw_videos/japanese
```

Videos removed from YouTube since publication are logged and skipped. The
`release/japanese/filter/japanese_new.tsv` paths already point at
`raw_videos/japanese/{video_id}.mp4`, matching this output.

## 2. Extract per-sentence frame folders

```bash
python scripts/extract_frames.py \
    --filter_tsv   release/japanese/filter/japanese_new.tsv \
    --metadata_tsv release/japanese/metadata/japanese.tsv \
    --output_dir   output/japanese \
    --max_frames   128
# -> output/japanese/{sent_id}/0000.jpg ...
```

## 3. Extract ResNet-50 features

Frames are keyed by `sent_id`, so extract with `--folder_key sent_id`:

```bash
python scripts/preprocess.py \
    --data_root   release/japanese/labels/baseline \
    --video_path  output/japanese \
    --output_dir  preprocessed/japanese \
    --folder_key  sent_id \
    --backbone    resnet50
# -> preprocessed/japanese/features/{sent_id}.npy  (+ vocab.json, stats.json)
```

## 4. Build the augmented training labels

Unpack the released augmented translations, or regenerate them:

```bash
mkdir -p labels_vsplit/japanese
tar -xzf release/japanese/labels_vsplit_augmented.tar.gz -C labels_vsplit/japanese

# (equivalently, regenerate from baseline + paraphrase jsonl)
# python scripts/make_augmented_split.py \
#     --clean_base release/japanese/labels/baseline \
#     --jsonl_root data/labels --jsonl_prefix jp \
#     --out_root   labels_vsplit/japanese
```

## 5. Train

Point a config's `label_dir` at the split you want — `release/<lang>/labels/baseline`
for the baseline, or an unpacked augmented LLM under `labels_vsplit/` — and set
`features_dir`/`preprocessed_dir` to step 3's output. The paper's config sets:

| Set | Regime |
|---|---|
| `configs/05` | JSL depth ablation (L1/L3/L6) |
| `configs/06` | JSL augmentation (100 ep, lr 4e-4) |
| `configs/07` | JSL fine-tuning (30 ep, lr 5e-5) |
| `configs/08` | Polish augmentation |
| `configs/09` | Polish fine-tuning |

```bash
# augmentation (or baseline)
python scripts/train.py --config configs/06/06transformer_slt_ja_clean_baseline_w.yaml \
    --seed 42 --checkpoint_dir checkpoints/06/baseline/seed42 --ckpt_metric wer

# fine-tuning: resume the final-epoch augmentation checkpoint
python scripts/train.py --config configs/07/07transformer_slt_ja_clean_ft_Qwen8B_w.yaml \
    --seed 42 --resume checkpoints/06/Qwen8B/seed42/latest.pt \
    --checkpoint_dir checkpoints/07/Qwen8B/seed42 --ckpt_metric wer
```

## 6. Evaluate

```bash
python scripts/evaluate.py \
    --config     configs/06/06transformer_slt_ja_clean_baseline_w.yaml \
    --checkpoint checkpoints/06/baseline/seed42/latest.pt \
    --output_dir results/06/baseline/seed42 \
    --beam_size  4 --eval_metrics_dir ../evaluation_metrics
```

Polish is identical — swap `japanese` → `polish` throughout (its released video
IDs, filter, metadata, baseline labels, and augmented archive are all under
`release/polish/`) and use `configs/08` (Polish augmentation) and `configs/09`
(Polish fine-tuning). Repeat training across seeds 42/123/2024 and aggregate with
`scripts/aggregate_seeds.py` to reproduce the paper's mean ± std.

---

## Quick smoke test (no downloads, no GPU)

To verify the whole pipeline mechanically on a tiny synthetic dataset — frame
extraction → feature extraction → augmentation → training → evaluation — run:

```bash
python tests/smoke_pipeline.py
```

It creates a handful of synthetic videos + labels + paraphrases under
`tests/_smoke/`, runs every stage on CPU in well under a minute, prints
`PASS`/`FAIL` for each step, and cleans nothing up so you can inspect the
intermediate artifacts. This exercises the exact scripts used above; it does not
reproduce paper numbers (the data is synthetic).
