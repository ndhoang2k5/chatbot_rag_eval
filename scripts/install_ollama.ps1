# Cai dat va khoi dong Ollama tren Windows
# Chay: powershell -ExecutionPolicy Bypass -File scripts/install_ollama.ps1

$ErrorActionPreference = "Stop"

function Test-OllamaInstalled {
    return [bool](Get-Command ollama -ErrorAction SilentlyContinue)
}

function Install-OllamaWinget {
    Write-Host "[1/4] Installing Ollama via winget..."
    winget install --id Ollama.Ollama -e --accept-source-agreements --accept-package-agreements
}

function Install-OllamaExe {
    Write-Host "[1/4] Downloading Ollama installer..."
    $installer = "$env:TEMP\OllamaSetup.exe"
    Invoke-WebRequest -Uri "https://ollama.com/download/OllamaSetup.exe" -OutFile $installer
    Write-Host "Running installer (follow GUI if shown)..."
    Start-Process -FilePath $installer -Wait
}

if (-not (Test-OllamaInstalled)) {
    try {
        Install-OllamaWinget
    } catch {
        Write-Host "winget failed, trying direct installer..."
        Install-OllamaExe
    }
}

# Refresh PATH (session + user profile so new terminals work)
$ollamaDir = "$env:LOCALAPPDATA\Programs\Ollama"
if (Test-Path $ollamaDir) {
    $env:Path = "$ollamaDir;$env:Path"
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if ($userPath -notlike "*$ollamaDir*") {
        [Environment]::SetEnvironmentVariable("Path", "$ollamaDir;$userPath", "User")
        Write-Host "Added Ollama to user PATH. Open a NEW terminal for 'ollama' to work globally."
    }
}

if (-not (Test-OllamaInstalled)) {
    Write-Host "ERROR: ollama command still not found."
    Write-Host "Please restart terminal or install manually from https://ollama.com/download"
    exit 1
}

Write-Host "[2/4] Ollama version:"
ollama --version

Write-Host "[3/4] Starting Ollama service..."
Start-Process "ollama" -ArgumentList "serve" -WindowStyle Hidden
Start-Sleep -Seconds 3

$model = $env:OLLAMA_MODEL
if (-not $model) { $model = "qwen2.5:3b" }

Write-Host "[4/4] Pulling model: $model (may take several minutes)..."
ollama pull $model

Write-Host ""
Write-Host "Done. Model already pulled in this install."
Write-Host ""
Write-Host "If 'ollama' is not recognized in a NEW terminal, either:"
Write-Host "  1) Close and reopen Cursor/terminal, OR"
Write-Host "  2) Use full path:"
Write-Host "     & `"$ollamaDir\ollama.exe`" list"
Write-Host ""
Write-Host "Run evaluation:"
Write-Host "  python scripts/run_eval_ragas.py --modes rag --limit 5 --score"
