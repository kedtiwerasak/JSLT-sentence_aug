# v5 depth ablation on the CLEAN (video-independent) split.
# Trains baseline at depth L1/L3/L6, then full GPU evaluation (semantic metrics in eval env).
# Sequential (8 GB GPU; ~2 GB/run so it fits, but kept sequential for clean logs).
$ErrorActionPreference = "Continue"
$env:TF_CPP_MIN_LOG_LEVEL = "3"

foreach ($N in 1, 3, 6) {
    $cfg  = "configs/05/05transformer_slt_ja_clean_baseline_L${N}_w.yaml"
    $ckpt = "checkpoints/05/baseline_clean_L${N}"
    $out  = "results/05/baseline_clean_L${N}"

    Write-Output "===== [$(Get-Date -Format o)] TRAIN L$N ====="
    conda run --no-capture-output -n transformer_slt python scripts/train.py --config $cfg --ckpt_metric wer
    Write-Output "===== [$(Get-Date -Format o)] EVAL L$N (eval env, GPU semantic metrics) ====="
    conda run --no-capture-output -n eval python scripts/evaluate.py --config $cfg --checkpoint "$ckpt/best.pt" --output_dir $out --beam_size 4
    Write-Output "===== [$(Get-Date -Format o)] DONE L$N -> $out ====="
}
Write-Output "===== [$(Get-Date -Format o)] ALL v5 RUNS COMPLETE ====="
