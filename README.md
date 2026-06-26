# All processes
## Data Preprocessing
```
python scripts/preprocess.py \
    --data_root  data/raw \
    --video_path data/raw/videos \
    --output_dir data/preprocessed \
    --backbone   resnet50 \
    --num_worker 4 \
    --folder_key sent_id
```
## Model Training
```
python scripts/train.py --config configs/transformer_slt_config.yaml
```
## Evaluation
```
python scripts/evaluate.py \
    --config      configs/transformer_slt_config.yaml \
    --checkpoint  checkpoints/transformer_slt/best.pt \
    --output_dir  results/test
```