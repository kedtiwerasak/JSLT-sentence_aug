V=${1:-01}

# Llama-8b
python scripts/train.py \
    --config configs/${V}/${V}transformer_slt_ja_fil_Llama8B_w.yaml \
    --ckpt_metric wer \
    --resume checkpoints/${V}/${V}fil_Llama8B/latest.pt

# Qwen-8B
python scripts/train.py \
    --config configs/${V}/${V}transformer_slt_ja_fil_Qwen8B_w.yaml \
    --ckpt_metric wer \
    --resume checkpoints/${V}/${V}fil_Qwen8B/latest.pt

# Gemma-9B
python scripts/train.py \
    --config configs/${V}/${V}transformer_slt_ja_fil_Gemma9B_w.yaml \
    --ckpt_metric wer \
    --resume checkpoints/${V}/${V}fil_Gemma9B/latest.pt

# All-LLMs
python scripts/train.py \
    --config configs/${V}/${V}transformer_slt_ja_fil_ALLMs_w.yaml \
    --ckpt_metric wer \
    --resume checkpoints/${V}/${V}fil_ALLMs/latest.pt
