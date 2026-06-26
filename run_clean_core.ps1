# Clean-split CORE augmentation matrix: baseline + 4 LLM aug models, 3 seeds each.
# Per (config, seed): train (transformer_slt) -> eval best.pt AND latest.pt (eval env, GPU, beam 4).
# After each condition's 3 seeds, aggregate the LATEST runs -> mean +/- std (reviewer #2).
# Order fast->slow so complete conditions land progressively. ~5-6 days total (ALLMs dominates).
$ErrorActionPreference = "Continue"
$env:TF_CPP_MIN_LOG_LEVEL = "3"

$names = "baseline", "Qwen8B", "Llama8B", "Gemma9B", "ALLMs"   # fast -> slow
$seeds = 42, 123, 2024

foreach ($name in $names) {
    $cfg = "configs/06/06transformer_slt_ja_clean_${name}_w.yaml"
    foreach ($S in $seeds) {
        $ckpt = "checkpoints/06/$name/seed$S"
        Write-Output "===== [$(Get-Date -Format o)] TRAIN $name seed$S ====="
        conda run --no-capture-output -n transformer_slt python scripts/train.py --config $cfg --seed $S --checkpoint_dir $ckpt --ckpt_metric wer
        Write-Output "===== [$(Get-Date -Format o)] EVAL $name seed$S (best + latest) ====="
        conda run --no-capture-output -n eval python scripts/evaluate.py --config $cfg --checkpoint "$ckpt/best.pt"   --output_dir "results/06/$name/seed$S"          --beam_size 4
        conda run --no-capture-output -n eval python scripts/evaluate.py --config $cfg --checkpoint "$ckpt/latest.pt" --output_dir "results/06/$name/seed${S}_latest"   --beam_size 4
    }
    Write-Output "===== [$(Get-Date -Format o)] AGGREGATE $name (latest, 3 seeds) ====="
    python scripts/aggregate_seeds.py "results/06/$name/seed42_latest" "results/06/$name/seed123_latest" "results/06/$name/seed2024_latest"
    Write-Output "===== [$(Get-Date -Format o)] DONE condition $name ====="
}
Write-Output "===== [$(Get-Date -Format o)] ALL clean-core runs COMPLETE ====="
