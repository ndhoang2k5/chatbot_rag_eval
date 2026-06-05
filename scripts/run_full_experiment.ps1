# Thuc nghiem day du 5 bien the + Ragas (Chuong 5)
# Yeu cau: ollama serve, FAISS index da build, pip install -r requirements-eval.txt
#
# Mau nhanh (20 cau/mode):
#   powershell -File scripts/run_full_experiment.ps1 -Limit 20
#
# Day du 500 cau (rat lau voi reasoning/multi_agent):
#   powershell -File scripts/run_full_experiment.ps1 -Limit 500

param(
    [int]$Limit = 50,
    [int]$Concurrency = 1
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

Write-Host "=== Kiem tra Ollama ===" -ForegroundColor Cyan
$health = Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -Method Get -ErrorAction SilentlyContinue
if (-not $health) {
    Write-Host "ERROR: Ollama khong chay. Chay: ollama serve" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path "storage\faiss_index\index.faiss")) {
    Write-Host "ERROR: Chua co FAISS index. Chay: python scripts/build_index.py" -ForegroundColor Red
    exit 1
}

$modes = @("baseline", "prompt", "rag", "rag_reasoning", "multi_agent")
Write-Host "=== Danh gia Ragas: limit=$Limit modes=$($modes -join ', ') ===" -ForegroundColor Cyan

python scripts/run_eval_ragas.py `
    --modes $modes `
    --limit $Limit `
    --concurrency $Concurrency `
    --score

Write-Host "=== Ket qua ===" -ForegroundColor Green
Write-Host "Predictions: results/predictions/"
Write-Host "Scores:      results/scores/"
Write-Host "So sanh:     results/scores/comparison.json"
Write-Host "Cap nhat bang trong docs/CHUONG_5_THUC_NGHIEM.md"
