# Build the Windows app folder. Run this on Windows after setup_windows.ps1.
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Error "Run setup_windows.ps1 first."
}
& .\.venv\Scripts\python.exe -m PyInstaller DocFlowAuto.spec --noconfirm
Write-Host "Built dist\DocFlowAuto\DocFlowAuto.exe"
Write-Host "Tesseract is not inside the exe. Install it separately if you want keyword reading."
