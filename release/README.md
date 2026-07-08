# Reproducibility release — YouTube-SL-25 (JSL & PSL subsets)

This directory reconstructs the exact data used in the paper **without**
redistributing any copyrighted video. It directly addresses the three
reproducibility requests from review:

1. **Training & evaluation code** — the rest of this repository (see
   [`../REPRODUCE.md`](../REPRODUCE.md) for the end-to-end pipeline).
2. **The video IDs used to train the models** — `*/video_ids_{train,dev,test}.txt`.
3. **The augmented translations** — `*/labels_vsplit_augmented.tar.gz`.

It also documents the **manual usability classification** (paper Table 2): both
the per-video labels (`*/filter/{lang}_new.tsv`, column `can_use`) and the
criteria used to assign them (`*/USABILITY_CRITERIA.md`).

Because YouTube-SL-25 distributes video *IDs* rather than the videos themselves,
some videos may have been removed by their uploaders since publication. Those
are skipped during download — the known limitation of any YouTube-sourced
corpus — while every retained sentence remains fully specified here by its
`sent_id`, source `video_id`, and timing.

## Contents (per language: `japanese/`, `polish/`)

| Path | What it is |
|---|---|
| `video_ids_{train,dev,test}.txt` | YouTube video IDs per split (video-disjoint, seed 42). Feed to `scripts/download_videos.py`. |
| `sent_ids_{train,dev,test}.txt` | Sentence IDs per split. |
| `split_manifest.json` | Split seed, 80/10/10 ratios, per-split sentence/video counts, and the full video-ID lists. |
| `filter/{lang}_new.tsv` | **Usability labels (Table 2).** Columns: `video_id`, `human_number` (signers visible), `can_use` (0/1/2/3), `video_path`. Only `can_use == 1` was kept. |
| `USABILITY_CRITERIA.md` | Definition of each of the four usability labels. |
| `metadata/{lang}.tsv` | Per-sentence timing: `sent_id`, `video_id`, `video_path`, `caption_path`, `start`, `end`, `sentence`. Drives frame extraction. |
| `labels/baseline/{train,dev,test}/labels.tsv` | The **original** (non-augmented) target sentences per split. 4 cols: `sent_id`, `video_id`, `sentence`, `tokenized_sentences`. |
| `labels_vsplit_augmented.tar.gz` | The **augmented translations**: LLM-paraphrased label splits for `Llama8B`, `Qwen8B`, `Gemma9B`, `ALLMs` (combined). Unpack into `labels_vsplit/{lang}/`. |

### Split summary (matches the paper)

| | videos (train/dev/test) | sentences (train/dev/test) |
|---|---|---|
| Japanese | 644 / 90 / 80 (814) | 20,985 / 2,478 / 2,551 (26,014) |
| Polish   | 115 / 11 / 14 (140) | 10,382 / 1,334 / 1,331 (13,047) |

### `can_use` label counts (Japanese; matches paper Table 2)

| `can_use` | Meaning | #Videos |
|---|---|--:|
| 0 | Unusable (>1 signer) | 82 |
| 1 | **Usable (kept)** | 814 |
| 2 | Masked / no face | 98 |
| 3 | Unsure | 70 |

## Unpacking the augmented translations

```bash
mkdir -p labels_vsplit/japanese
tar -xzf release/japanese/labels_vsplit_augmented.tar.gz -C labels_vsplit/japanese
# -> labels_vsplit/japanese/{Llama8B,Qwen8B,Gemma9B,ALLMs}/{filtered,filetered_in_dev}/{train,dev,test}/labels.tsv
```

Each augmented `labels.tsv` uses the same 4-column format as the baseline: for
every original sentence it keeps the original row and adds one row per LLM
paraphrase (sharing `sent_id` and `video_id`). `filtered` = original dev (V1);
`filetered_in_dev` = augmented dev (V2). The augmented splits can also be
**regenerated** from the baseline splits with `scripts/make_augmented_split.py`.

## Reconstructing the dataset

See [`../REPRODUCE.md`](../REPRODUCE.md). In short:

```bash
# 1. download the source videos from their IDs
python scripts/download_videos.py \
    --video_ids release/japanese/video_ids_train.txt \
                release/japanese/video_ids_dev.txt \
                release/japanese/video_ids_test.txt \
    --output_dir raw_videos/japanese

# 2. cut per-sentence frame folders
python scripts/extract_frames.py \
    --filter_tsv   release/japanese/filter/japanese_new.tsv \
    --metadata_tsv release/japanese/metadata/japanese.tsv \
    --output_dir   output/japanese

# 3. extract ResNet-50 features  ->  4. train  ->  5. evaluate  (see REPRODUCE.md)
```
