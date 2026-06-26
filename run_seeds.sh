# Multi-seed runner (reviewer point #2): train + evaluate over several seeds,
# then aggregate to mean +/- std. Edit CFG / SEEDS / TAG as needed.
#
# Uses the eval conda env for evaluation (has bleurt/comet/bert-score + GPU CUDA).
#   training env: transformer_slt   |   eval env: eval
SEEDS=${SEEDS:-"42 123 2024"}
CFG=${1:-configs/01/01transformer_slt_ja_fil_Qwen8B_w.yaml}
TAG=${2:-01fil_Qwen8B}

DIRS=""
for S in $SEEDS; do
    CKPT="checkpoints/seeds/${TAG}/seed${S}"
    OUT="results/seeds/${TAG}/seed${S}"
    # train (transformer_slt env)
    conda run --no-capture-output -n transformer_slt python scripts/train.py \
        --config "$CFG" --seed "$S" --ckpt_metric wer --checkpoint_dir "$CKPT"
    # evaluate (eval env, GPU semantic metrics)
    conda run --no-capture-output -n eval python scripts/evaluate.py \
        --config "$CFG" --checkpoint "$CKPT/best.pt" --output_dir "$OUT" --beam_size 4
    DIRS="$DIRS $OUT"
done

python scripts/aggregate_seeds.py $DIRS
