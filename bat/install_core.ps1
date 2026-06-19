$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$VenvDir = Join-Path $ProjectRoot ".build_venv"
$PythonExe = Join-Path $VenvDir "Scripts\python.exe"
$Requirements = Join-Path $ProjectRoot "requirements.txt"

function New-Venv {
    Write-Host ""
    Write-Host "[*] Creating Python virtual environment" -ForegroundColor Cyan
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.12 -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) {
            & py -3.11 -m venv $VenvDir
        }
    }
    elseif (Get-Command python -ErrorAction SilentlyContinue) {
        & python -m venv $VenvDir
    }
    else {
        throw "Python was not found. Please install Python 3.11 or 3.12 first."
    }

    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $PythonExe)) {
        throw "Could not create .build_venv."
    }
}

function Invoke-Python {
    param(
        [string]$Title,
        [string[]]$Arguments
    )
    Write-Host ""
    Write-Host "[*] $Title" -ForegroundColor Cyan
    & $PythonExe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Title failed with exit code $LASTEXITCODE"
    }
}

Write-Host "Watermask core setup" -ForegroundColor Green
Write-Host "Project: $ProjectRoot"

if (-not (Test-Path $PythonExe)) {
    New-Venv
}

if (-not (Test-Path $Requirements)) {
    throw "requirements.txt was not found."
}

Invoke-Python "Upgrading pip tooling" @("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel")
Invoke-Python "Installing core requirements" @("-m", "pip", "install", "-r", $Requirements)
Invoke-Python "Verifying runtime" @(
    "-c",
    "import cv2, numpy, imageio_ffmpeg; from PIL import Image; print('cv2', cv2.__version__); print('numpy', numpy.__version__); print('ffmpeg', imageio_ffmpeg.get_ffmpeg_exe()); print('OK')"
)

Write-Host ""
Write-Host "[OK] Core environment is ready." -ForegroundColor Green
Write-Host "Run START.bat to open the app."
Write-Host "Optional models:"
Write-Host "  bat\install_lama_refine.bat"
Write-Host "  bat\download_lama_model.bat"
Write-Host "  bat\install_pytorch_cuda.bat"
Write-Host "  bat\install_propainter.bat"
