$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$venvDir = Join-Path $ProjectRoot ".build_venv"
$pythonExe = Join-Path $venvDir "Scripts\python.exe"
$CoreInstaller = Join-Path $PSScriptRoot "install_core.ps1"
$LamaRequirements = Join-Path $ProjectRoot "requirements-lama.txt"

function Invoke-Step {
    param(
        [string]$Title,
        [string[]]$Arguments
    )

    Write-Host ""
    Write-Host "[*] $Title" -ForegroundColor Cyan
    & $pythonExe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Title failed with exit code $LASTEXITCODE"
    }
}

Write-Host "LaMA refine environment setup for Water Clean" -ForegroundColor Green
Write-Host "Project: $ProjectRoot"
Write-Host "Target environment: $venvDir"

if (-not (Test-Path $pythonExe)) {
    Write-Host ""
    Write-Host "[*] Core environment missing; installing core first" -ForegroundColor Cyan
    & powershell -NoProfile -ExecutionPolicy Bypass -File $CoreInstaller
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $pythonExe)) {
        throw "Core setup failed."
    }
}

Invoke-Step "Upgrading pip tooling" @("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel")
Invoke-Step "Installing CPU PyTorch" @("-m", "pip", "install", "--upgrade", "torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cpu")

Write-Host ""
Write-Host "[*] Installing iopaint" -ForegroundColor Cyan
if (Test-Path $LamaRequirements) {
    & $pythonExe -m pip install --upgrade -r $LamaRequirements
}
else {
    & $pythonExe -m pip install --upgrade iopaint
}
if ($LASTEXITCODE -ne 0) {
    Write-Host "[!] Full iopaint install failed; trying lean install path..." -ForegroundColor Yellow
    & $pythonExe -m pip install --upgrade iopaint --no-deps
    if ($LASTEXITCODE -ne 0) {
        throw "iopaint install failed."
    }
    Invoke-Step "Installing lean iopaint runtime dependencies" @(
        "-m", "pip", "install", "--upgrade",
        "pydantic", "typer", "einops", "omegaconf", "easydict", "yacs",
        "loguru", "PyYAML", "tqdm", "click", "psutil"
    )
}

Invoke-Step "Verifying refine runtime imports" @(
    "-c",
    "import cv2, numpy, torch; from PIL import Image; from iopaint.model_manager import ModelManager; from iopaint.schema import HDStrategy, LDMSampler, InpaintRequest; print('OK')"
)

Write-Host ""
Write-Host "[OK] LaMA refine environment is ready." -ForegroundColor Green
Write-Host "Run bat\download_lama_model.bat if the model file is not installed yet."
