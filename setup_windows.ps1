# DocFlow Auto setup for Windows.
# Creates .venv, installs the pinned packages, and prints how to start.
# Tesseract is optional and is not installed by this script.

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$python = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.12 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)"
    if ($LASTEXITCODE -eq 0) { $python = "py -3.12" }
}
if (-not $python) {
    if (Get-Command python -ErrorAction SilentlyContinue) {
        & python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)"
        if ($LASTEXITCODE -eq 0) { $python = "python" }
    }
}
if (-not $python) {
    Write-Error "Python 3.12 or newer is required. Install it from python.org and rerun this script."
}

if (-not (Test-Path ".venv")) {
    Invoke-Expression "$python -m venv .venv"
}
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host ""
Write-Host "Setup finished."
Write-Host "Start the app with:  .\.venv\Scripts\python.exe -m DocFLowAuto"
Write-Host "Or double-click run.bat"
Write-Host ""
Write-Host "Optional keyword reading: install Tesseract OCR from the UB Mannheim build"
Write-Host "  https://github.com/UB-Mannheim/tesseract/wiki"
Write-Host "Include the English and Hindi language data. The app looks on PATH and in"
Write-Host "  C:\Program Files\Tesseract-OCR\tesseract.exe"
Write-Host "The app still runs without Tesseract. Uncertain pages stay unmarked so you can choose the type."
