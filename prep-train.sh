V=${1:-01}

# Llama-8b
python scripts/preprocess.py \
    --data_root    D:/SL_dataset/dataset/09YouTube-SL-25/data/labels/Llama8B/filtered \
    --video_path   D:/SL_dataset/dataset/09YouTube-SL-25/output/japanese \
    --output_dir   ./preprocessed/japanese/${V}/${V}fil_Llama8B \
    --features_dir C:/Users/plug/Desktop/preprocessed/japanese/features/resnet50 \
    --backbone     resnet50 \
    --num_workers  4 \
    --folder_key   sent_id \
    --no_copy_labels

python scripts/train.py --config configs/${V}/${V}transformer_slt_ja_fil_Llama8B_w.yaml --ckpt_metric wer

# Qwen-8B
python scripts/preprocess.py \
    --data_root    D:/SL_dataset/dataset/09YouTube-SL-25/data/labels/Qwen8B/filtered \
    --video_path   D:/SL_dataset/dataset/09YouTube-SL-25/output/japanese \
    --output_dir   ./preprocessed/japanese/${V}/${V}fil_Qwen8B \
    --features_dir C:/Users/plug/Desktop/preprocessed/japanese/features/resnet50 \
    --backbone     resnet50 \
    --num_workers  4 \
    --folder_key   sent_id \
    --no_copy_labels

python scripts/train.py --config configs/${V}/${V}transformer_slt_ja_fil_Qwen8B_w.yaml --ckpt_metric wer

# Gemma-9B
python scripts/preprocess.py \
    --data_root    D:/SL_dataset/dataset/09YouTube-SL-25/data/labels/Gemma9B/filtered \
    --video_path   D:/SL_dataset/dataset/09YouTube-SL-25/output/japanese \
    --output_dir   ./preprocessed/japanese/${V}/${V}fil_Gemma9B \
    --features_dir C:/Users/plug/Desktop/preprocessed/japanese/features/resnet50 \
    --backbone     resnet50 \
    --num_workers  4 \
    --folder_key   sent_id \
    --no_copy_labels

python scripts/train.py --config configs/${V}/${V}transformer_slt_ja_fil_Gemma9B_w.yaml --ckpt_metric wer


# All-LLMs
python scripts/preprocess.py \
    --data_root    D:/SL_dataset/dataset/09YouTube-SL-25/data/labels/ALLMs/filtered \
    --video_path   D:/SL_dataset/dataset/09YouTube-SL-25/output/japanese \
    --output_dir   ./preprocessed/japanese/${V}/${V}fil_ALLMs \
    --features_dir C:/Users/plug/Desktop/preprocessed/japanese/features/resnet50 \
    --backbone     resnet50 \
    --num_workers  4 \
    --folder_key   sent_id \
    --no_copy_labels

python scripts/train.py --config configs/${V}/${V}transformer_slt_ja_fil_ALLMs_w.yaml --ckpt_metric wer
