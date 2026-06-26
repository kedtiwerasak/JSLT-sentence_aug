# Evaluate the FINAL-EPOCH (latest.pt) checkpoints for the v5 depth ablation,
# to confirm the depth trend holds with final-epoch (not WER-optimal) checkpoints.
# Writes to *_latest output dirs (best.pt results preserved).
$ErrorActionPreference = "Continue"
$env:TF_CPP_MIN_LOG_LEVEL = "3"

foreach ($N in 1, 3, 6) {
    $cfg  = "configs/05/05transformer_slt_ja_clean_baseline_L${N}_w.yaml"
    $ckpt = "checkpoints/05/baseline_clean_L${N}/latest.pt"
    $out  = "results/05/baseline_clean_L${N}_latest"
    Write-Output "===== [$(Get-Date -Format o)] EVAL latest L$N ====="
    conda run --no-capture-output -n eval python scripts/evaluate.py --config $cfg --checkpoint $ckpt --output_dir $out --beam_size 4
    Write-Output "===== [$(Get-Date -Format o)] DONE latest L$N -> $out ====="
}
Write-Output "===== [$(Get-Date -Format o)] ALL latest evals COMPLETE ====="
