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

Set a config's `label_dir` to the split you want and `features_dir`/`preprocessed_dir`
to step 3's output. Configs are grouped by language × checkpoint-selection strategy
(see the README "Config sets"):

| Group | Regime |
|---|---|
| `configs/japanese_v1/` | JSL, original-dev selection (V1): `baseline`, `aug_*`, `ft_*` |
| `configs/japanese_v2/` | JSL, augmented-dev selection (V2): `baseline`, `aug_*`, `ft_*` |
| `configs/polish_v1/` | Polish (V1): `baseline`, `aug_*`, `ft_*` |
| `configs/depth_ablation/` | JSL depth ablation `baseline_L{1,3,6}` |

```bash
# augmentation (or baseline)
python scripts/train.py --config configs/japanese_v2/aug_Qwen8B.yaml \
    --seed 42 --checkpoint_dir checkpoints/japanese_v2/aug_Qwen8B/seed42 --ckpt_metric wer

# fine-tuning: resume the final-epoch augmentation checkpoint
python scripts/train.py --config configs/japanese_v2/ft_Qwen8B.yaml \
    --seed 42 --resume checkpoints/japanese_v2/aug_Qwen8B/seed42/latest.pt \
    --checkpoint_dir checkpoints/japanese_v2/ft_Qwen8B/seed42 --ckpt_metric wer
```

## 6. Evaluate

```bash
python scripts/evaluate.py \
    --config     configs/japanese_v2/baseline.yaml \
    --checkpoint checkpoints/japanese_v2/baseline/seed42/latest.pt \
    --output_dir results/japanese_v2/baseline/seed42 \
    --beam_size  4 --eval_metrics_dir ../evaluation_metrics
```

Polish is identical — swap `japanese` → `polish` throughout (its released video
IDs, filter, metadata, baseline labels, and augmented archive are all under
`release/polish/`) and use the `configs/polish_v1/` configs. Repeat training across
seeds 42/123/2024 and aggregate with `scripts/aggregate_seeds.py` to reproduce the
paper's mean ± std.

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
