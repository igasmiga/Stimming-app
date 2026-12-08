$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonPath = Join-Path $projectRoot ".ml-venv\Scripts\python.exe"
$appPath = Join-Path $projectRoot "app.py"

if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw "Brak środowiska .ml-venv. Utwórz je i zainstaluj requirements.txt."
}

Set-Location -LiteralPath $projectRoot
Write-Host "Uruchamiam Stimalyzer: http://127.0.0.1:8501" -ForegroundColor Cyan
Write-Host "Jeśli przeglądarka pokazuje starą stronę, naciśnij Ctrl+Shift+R." -ForegroundColor DarkGray
& $pythonPath -m streamlit run $appPath
