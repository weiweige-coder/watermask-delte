$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

function Invoke-Script {
    param(
        [string]$Title,
        [string]$ScriptName
    )

    $ScriptPath = Join-Path $PSScriptRoot $ScriptName
    if (-not (Test-Path $ScriptPath)) {
        throw "$ScriptName was not found."
    }

    Write-Host ""
    Write-Host "========== $Title ==========" -ForegroundColor Cyan
    & powershell -NoProfile -ExecutionPolicy Bypass -File $ScriptPath
    if ($LASTEXITCODE -ne 0) {
        throw "$Title failed with exit code $LASTEXITCODE"
    }
}

Write-Host "Watermask full setup" -ForegroundColor Green
Write-Host "This installs the core app, LaMA, and ProPainter pretrained models."
Write-Host "It does not force CUDA PyTorch. Run bat\install_pytorch_cuda.bat after this if you have an NVIDIA GPU."

Invoke-Script "Core app" "install_core.ps1"
Invoke-Script "LaMA refine environment" "install_lama_refine.ps1"
Invoke-Script "LaMA pretrained model" "download_lama_model.ps1"
Invoke-Script "ProPainter pretrained model" "install_propainter.ps1"

Write-Host ""
Write-Host "[OK] Full setup is ready." -ForegroundColor Green
