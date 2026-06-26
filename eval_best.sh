V=${1:-01}

python scripts/evaluate.py \
    --config      configs/${V}/${V}transformer_slt_ja_fil_baseline_w.yaml \
    --checkpoint  checkpoints/${V}/${V}fil_baseline/best.pt \
    --output_dir  results/${V}/${V}fil_baseline_best \
    --beam_size  4

python scripts/evaluate.py \
    --config      configs/${V}/${V}transformer_slt_ja_fil_Llama8B_w.yaml \
    --checkpoint  checkpoints/${V}/${V}fil_Llama8B/best.pt \
    --output_dir  results/${V}/${V}fil_Llama8B_best \
    --beam_size  4

python scripts/evaluate.py \
    --config      configs/${V}/${V}transformer_slt_ja_fil_Qwen8B_w.yaml \
    --checkpoint  checkpoints/${V}/${V}fil_Qwen8B/best.pt \
    --output_dir  results/${V}/${V}fil_Qwen8B_best \
    --beam_size  4

python scripts/evaluate.py \
    --config      configs/${V}/${V}transformer_slt_ja_fil_Gemma9B_w.yaml \
    --checkpoint  checkpoints/${V}/${V}fil_Gemma9B/best.pt \
    --output_dir  results/${V}/${V}fil_Gemma9B_best \
    --beam_size  4

python scripts/evaluate.py \
    --config      configs/${V}/${V}transformer_slt_ja_fil_ALLMs_w.yaml \
    --checkpoint  checkpoints/${V}/${V}fil_ALLMs/best.pt \
    --output_dir  results/${V}/${V}fil_ALLMs_best \
    --beam_size  4
    