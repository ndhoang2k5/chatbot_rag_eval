# Chạy tiếp eval Salework sau khi tạm dừng
# Yêu cầu: Ollama đang chạy; đóng Chrome/tab nặng nếu gặp WinError 1455

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

$env:DATASET_PROFILE = "salework"
$env:TRANSFORMERS_NO_TF = "1"
$env:USE_TF = "0"
$env:CUDA_VISIBLE_DEVICES = ""

Write-Host "=== Resume Salework eval (5/7 mode da xong) ===" -ForegroundColor Cyan
Write-Host "Neu loi WinError 1455: khoi dong lai may, tang file phan trang Windows, dong Ollama roi mo lai."
Write-Host ""

python scripts/run_salework_evaluation.py --limit 50 --all-modes --score --concurrency 1 --resume
