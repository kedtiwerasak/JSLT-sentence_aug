@echo off
:: ============================================================================
:: install.cmd
:: Full setup script for the TransformerSLT conda environment on Windows.
::
:: Usage:
::   install.cmd              -- create env + install everything
::   install.cmd --skip-env   -- skip conda env creation (env already exists)
::
:: Requirements:
::   - Anaconda or Miniconda in PATH
::   - NVIDIA GPU with CUDA 13.0 drivers (adjust CUDA_TAG below otherwise)
:: ============================================================================

setlocal

:: -- Configuration ------------------------------------------------------------
set ENV_NAME=transformer_slt
set PYTHON_VER=3.11

:: Change this to match your CUDA version:
::   cu130 = CUDA 13.0   cu128 = CUDA 12.8   cu124 = CUDA 12.4   cpu = CPU only
set CUDA_TAG=cu130
set TORCH_INDEX=https://download.pytorch.org/whl/%CUDA_TAG%

:: Paths to local evaluation_metrics packages.
:: Point this at your checkout of the evaluation_metrics project (holds
:: statistic_base.py / lm_base.py and the bert_score, bleurt, COMET sources).
set EVAL_DIR=evaluation_metrics
set BERT_SCORE_DIR=%EVAL_DIR%\bert_score
set BLEURT_DIR=%EVAL_DIR%\bleurt
set COMET_DIR=%EVAL_DIR%\COMET

echo.
echo ============================================================
echo   TransformerSLT - Environment Setup
echo ============================================================
echo   Env name   : %ENV_NAME%
echo   Python     : %PYTHON_VER%
echo   CUDA tag   : %CUDA_TAG%
echo   Torch index: %TORCH_INDEX%
echo   Eval dir   : %EVAL_DIR%
echo ============================================================
echo.

:: -- Parse arguments ----------------------------------------------------------
set SKIP_ENV=0
if "%1"=="--skip-env" set SKIP_ENV=1

:: -- Step 1: Create conda environment -----------------------------------------
if %SKIP_ENV%==0 (
    echo [1/6] Creating conda environment "%ENV_NAME%" with Python %PYTHON_VER% ...
    conda env create -f environment.yml
    if errorlevel 1 (
        echo [WARN] env create failed - trying to update existing env instead.
        conda env update -n %ENV_NAME% -f environment.yml --prune
        if errorlevel 1 goto :error
    )
) else (
    echo [1/6] Skipping conda env creation ^(--skip-env^).
)

:: -- Activate environment -----------------------------------------------------
echo.
echo [*] Activating environment "%ENV_NAME%" ...
call conda activate %ENV_NAME%
if errorlevel 1 (
    echo [ERROR] Could not activate conda environment "%ENV_NAME%".
    echo         Try running this script from an Anaconda Prompt.
    goto :error
)

:: -- Step 2: Install PyTorch with correct CUDA version ------------------------
echo.
echo [2/6] Installing PyTorch for %CUDA_TAG% ...
pip install torch torchvision --index-url %TORCH_INDEX%
if errorlevel 1 goto :error

python -c "import torch; print('  torch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

:: -- Step 3: Install remaining pip requirements (from PyPI) -------------------
echo.
echo [3/6] Installing remaining requirements from PyPI ...
pip install sacrebleu>=2.3.0 rouge-score>=0.1.3 tensorboard>=2.14.0 tf-slim>=1.1 "tensorflow[and-cuda]>=2.15,<2.21"
if errorlevel 1 goto :error

python -c "import nltk; nltk.download('wordnet', quiet=True); nltk.download('omw-1.4', quiet=True); print('  NLTK data downloaded.')"

:: -- Step 4: Install local BERTScore ------------------------------------------
echo.
echo [4/6] Installing BERTScore from %BERT_SCORE_DIR% ...
if exist "%BERT_SCORE_DIR%\setup.py" (
    pip install -e "%BERT_SCORE_DIR%"
    if errorlevel 1 echo [WARN] BERTScore install failed - skipping.
) else (
    echo [WARN] BERTScore not found at %BERT_SCORE_DIR% - skipping.
)

:: -- Step 5: Install local BLEURT ---------------------------------------------
echo.
echo [5/6] Installing BLEURT from %BLEURT_DIR% ...
if exist "%BLEURT_DIR%\setup.py" (
    pip install -e "%BLEURT_DIR%"
    if errorlevel 1 echo [WARN] BLEURT install failed - skipping.
) else (
    echo [WARN] BLEURT not found at %BLEURT_DIR% - skipping.
)

:: -- Step 6: Install local COMET ----------------------------------------------
echo.
echo [6/6] Installing COMET from %COMET_DIR% ...
if exist "%COMET_DIR%\pyproject.toml" (
    pip install -e "%COMET_DIR%"
    if errorlevel 1 echo [WARN] COMET install failed - skipping.
) else (
    echo [WARN] COMET not found at %COMET_DIR% - skipping.
)

:: -- Final verification -------------------------------------------------------
echo.
echo ============================================================
echo   Verifying installation ...
echo ============================================================
python -c "import torch, torchvision, numpy, cv2, yaml, sacrebleu, rouge_score, nltk, pandas; print('  torch       :', torch.__version__); print('  torchvision :', torchvision.__version__); print('  numpy       :', numpy.__version__); print('  opencv      :', cv2.__version__); print('  sacrebleu   :', sacrebleu.__version__); print('  CUDA avail  :', torch.cuda.is_available()); print('  GPU         :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'); print(); print('  All core packages OK.')"

python -c "import sys; sys.path.insert(0,'evaluation_metrics'); from statistic_base import cal_bleu; from lm_base import cal_bert_score; print('  evaluation_metrics imports OK.')"
if errorlevel 1 echo [WARN] evaluation_metrics import check failed - run scripts/evaluate.py later to diagnose.

echo.
echo ============================================================
echo   Setup complete!
echo.
echo   Activate with:  conda activate %ENV_NAME%
echo.
echo   Quick start:
echo     1. python scripts/preprocess.py
echo            --data_root  data/raw
echo            --video_path data/raw/videos
echo            --output_dir data/preprocessed
echo     2. python scripts/train.py --config configs/transformer_slt_config.yaml
echo     3. python scripts/evaluate.py
echo            --config    configs/transformer_slt_config.yaml
echo            --checkpoint checkpoints/transformer_slt/best.pt
echo            --output_dir results/test
echo ============================================================
echo.
goto :eof

:error
echo.
echo [ERROR] Setup failed. See messages above.
exit /b 1
