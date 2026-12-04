# DocFlow Auto setup for Windows.
# Creates .venv, installs the pinned packages, and prints how to start.
# Tesseract is optional and is not installed by this script.

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

# PowerShell 7 turns a non-zero exit from py.exe into a terminating error.
# Asking for Python 3.13 when only 3.10 is installed did that and skipped 3.10.
# The launcher list exits 0, so read it instead of probing missing versions.
$python = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    $savedPreference = $ErrorActionPreference
    $savedNative = $null
    $trackNative = Test-Path variable:PSNativeCommandUseErrorActionPreference
    if ($trackNative) {
        $savedNative = $PSNativeCommandUseErrorActionPreference
        $PSNativeCommandUseErrorActionPreference = $false
    }
    $ErrorActionPreference = "Continue"
    $listing = (& py -0 2>&1 | Out-String)
    $ErrorActionPreference = $savedPreference
    if ($trackNative) { $PSNativeCommandUseErrorActionPreference = $savedNative }
    foreach ($version in @("3.13", "3.12", "3.11", "3.10")) {
        if ($listing -match "-$version") {
            $python = "py -$version"
            break
        }
    }
}
if (-not $python -and (Get-Command python -ErrorAction SilentlyContinue)) {
    & python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"
    if ($LASTEXITCODE -eq 0) { $python = "python" }
}
if (-not $python) {
    Write-Error "Python 3.10 or newer is required. Install it from python.org and rerun this script."
}

if (-not (Test-Path ".venv")) {
    Invoke-Expression "$python -m venv .venv"
}
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host ""
Write-Host "Setup finished."
Write-Host "Start the app with:  .\run.bat"
Write-Host "Or:  .\.venv\Scripts\python.exe -m DocFLowAuto"
Write-Host ""
Write-Host "Optional keyword reading: install Tesseract OCR from the UB Mannheim build"
Write-Host "  https://github.com/UB-Mannheim/tesseract/wiki"
Write-Host "Include the English and Hindi language data. The app looks on PATH and in"
Write-Host "  C:\Program Files\Tesseract-OCR\tesseract.exe"
Write-Host "The app still runs without Tesseract. Uncertain pages stay unmarked so you can choose the type."
