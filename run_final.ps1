# Lance toutes les expériences finales et prépare les résultats pour le rapport.
# Usage (PowerShell, à la racine du projet) :
#   .\run_final.ps1                 # sans LLM (~10-20 min)
#   .\run_final.ps1 -WithLLM        # + B3, vote pondéré, débat via Ollama
#   .\run_final.ps1 -Prudential     # + benchmark Prudential (jeton Kaggle requis)
param(
    [switch]$WithLLM,
    [switch]$Prudential,
    [string]$OllamaModel = "qwen2.5:7b",
    [int]$LlmSample = 200,
    [int]$CollabSample = 50
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } else { "python" }

Write-Host "== 1. Tests ==" -ForegroundColor Cyan
& $py -m pytest -q
if ($LASTEXITCODE -ne 0) { Write-Host "Attention : des tests échouent (envoie la sortie). Les expériences continuent." -ForegroundColor Yellow }

if ($Prudential) {
    Write-Host "== 2. Prudential (levier B) ==" -ForegroundColor Cyan
    if (-not (Test-Path "data\raw\prudential\train.csv")) { & $py experiments\data\fetch_prudential.py }
    & $py experiments\underwriting\prudential_decision.py
}

$args_ = @()
if ($WithLLM) {
    Write-Host "== Vérification d'Ollama ==" -ForegroundColor Cyan
    try { Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -TimeoutSec 5 | Out-Null }
    catch { Write-Host "Ollama ne répond pas. Lance 'ollama serve' puis 'ollama pull $OllamaModel'." -ForegroundColor Red; exit 1 }
    $env:LLM_PROVIDER = "ollama"
    $env:OLLAMA_MODEL = $OllamaModel
    $args_ += @("--with-llm", "--llm-sample", $LlmSample, "--collab-sample", $CollabSample)
}

Write-Host "== 3. Expériences finales ==" -ForegroundColor Cyan
& $py -m experiments.final.run_all @args_
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host ""
Write-Host "Terminé. Résultats : experiments\final\results\RESULTS.md" -ForegroundColor Green
