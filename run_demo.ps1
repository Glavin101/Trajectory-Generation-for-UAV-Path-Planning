# run_demo.ps1 -- One-shot demo: venv setup, fast training, and evaluation on CPU.
# Usage: .\run_demo.ps1

$ErrorActionPreference = "Stop"
$PythonPath = ".venv\Scripts\python.exe"

# 1. Create venv if it doesn't exist
if (-not (Test-Path $PythonPath)) {
    Write-Host "[demo] Creating virtual environment..." -ForegroundColor Cyan
    python3 -m venv .venv
} else {
    Write-Host "[demo] Virtual environment already exists." -ForegroundColor Green
}

# 2. Install dependencies
Write-Host "[demo] Installing dependencies..." -ForegroundColor Cyan
& $PythonPath -m pip install --quiet --upgrade pip
& $PythonPath -m pip install --quiet -r requirements.txt

# 3. Train a small model on CPU (fast config)
Write-Host "[demo] Training fast model on CPU..." -ForegroundColor Cyan
& $PythonPath train.py `
    --epochs 3 `
    --batch-size 32 `
    --data-size 500 `
    --d-model 64 `
    --n-layers 2 `
    --n-heads 2 `
    --save runs/fast.pt

# 4. Evaluate against classical planners
Write-Host "[demo] Evaluating diffusion vs A* vs RRT*..." -ForegroundColor Cyan
& $PythonPath eval.py `
    --model runs/fast.pt `
    --num-worlds 5 `
    --steps 16 `
    --out runs/eval_fast

Write-Host "[demo] Done. Check runs/eval_fast/ for figures and metrics." -ForegroundColor Green