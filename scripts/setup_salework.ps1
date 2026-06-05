# Thiết lập đánh giá Salework (dữ liệu mới 3392 SP + 75k hội thoại)
param(
    [int]$EvalLimit = 500,
    [switch]$SkipModel,
    [switch]$RunEval,
    [int]$RunLimit = 50
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..
$env:DATASET_PROFILE = "salework"

Write-Host "=== 1. Import du lieu ===" -ForegroundColor Cyan
python scripts/import_salework_data.py

Write-Host "=== 2. Tao tap eval ($EvalLimit mau) ===" -ForegroundColor Cyan
python scripts/build_eval_salework.py --limit $EvalLimit

Write-Host "=== 3. Build FAISS index ===" -ForegroundColor Cyan
python scripts/build_index_salework.py

if (-not $SkipModel) {
    Write-Host "=== 4. Ollama model Salework (Modelfile) ===" -ForegroundColor Cyan
    powershell -File scripts/create_ollama_salework_model.ps1
}

if ($RunEval) {
    Write-Host "=== 5. Danh gia (mau $RunLimit) ===" -ForegroundColor Cyan
    python scripts/run_salework_evaluation.py --limit $RunLimit --prompt-only --score
}

Write-Host "=== Xong ===" -ForegroundColor Green
Write-Host "Bao cao: results/scores/salework_comparison.json"
Write-Host "Huong dan: docs/DANH_GIA_SALEWORK.md"
