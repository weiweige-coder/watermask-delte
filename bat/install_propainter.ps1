$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $ProjectRoot ".build_venv\Scripts\python.exe"
$CoreInstaller = Join-Path $PSScriptRoot "install_core.ps1"
$LocalReqFile = Join-Path $ProjectRoot "requirements-propainter.txt"
$PropainterRoot = Join-Path $ProjectRoot "models\propainter"
$RepoDir = Join-Path $PropainterRoot "ProPainter"
$WeightsDir = Join-Path $RepoDir "weights"
$RepoUrl = "https://github.com/sczhou/ProPainter.git"
$WeightUrls = @{
    "ProPainter.pth" = "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/ProPainter.pth"
    "recurrent_flow_completion.pth" = "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/recurrent_flow_completion.pth"
    "raft-things.pth" = "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/raft-things.pth"
}
$MinWeightBytes = 10MB

function Invoke-Step {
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

Write-Host "ProPainter setup for Water Clean" -ForegroundColor Green
Write-Host "Project: $ProjectRoot"

if (-not (Test-Path $PythonExe)) {
    Write-Host ""
    Write-Host "[*] Core environment missing; installing core first" -ForegroundColor Cyan
    & powershell -NoProfile -ExecutionPolicy Bypass -File $CoreInstaller
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $PythonExe)) {
        throw "Core setup failed."
    }
}

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "Git was not found. Install Git for Windows first."
}

if (-not (Test-Path $PropainterRoot)) {
    New-Item -ItemType Directory -Path $PropainterRoot -Force | Out-Null
}

if (-not (Test-Path $RepoDir)) {
    Write-Host ""
    Write-Host "[*] Cloning ProPainter official repository" -ForegroundColor Cyan
    git clone $RepoUrl $RepoDir
    if ($LASTEXITCODE -ne 0) {
        throw "git clone failed with exit code $LASTEXITCODE"
    }
}
else {
    Write-Host ""
    Write-Host "[*] ProPainter repository already exists: $RepoDir" -ForegroundColor Cyan
}

Invoke-Step "Upgrading pip tooling" @("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel")

Write-Host ""
Write-Host "[*] Checking PyTorch" -ForegroundColor Cyan
& $PythonExe -c "import torch, torchvision; print('torch ready')"
if ($LASTEXITCODE -ne 0) {
    Invoke-Step "Installing CPU PyTorch fallback" @("-m", "pip", "install", "torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cpu")
    Write-Host "[!] CPU PyTorch installed. For GPU speed, run bat\install_pytorch_cuda.bat after this." -ForegroundColor Yellow
}

$ReqFile = Join-Path $RepoDir "requirements.txt"
if (Test-Path $ReqFile) {
    $FilteredReq = Join-Path $env:TEMP "propainter_requirements_no_torch.txt"
    Get-Content $ReqFile |
        Where-Object {
            $line = $_.Trim()
            $line -and
            -not $line.StartsWith("#") -and
            $line -notmatch "^(torch|torchvision|torchaudio)([=<> ]|$)"
        } |
        Set-Content -Path $FilteredReq -Encoding UTF8
    Invoke-Step "Installing ProPainter requirements except torch" @("-m", "pip", "install", "-r", $FilteredReq)
}

if (Test-Path $LocalReqFile) {
    Invoke-Step "Installing compatible ProPainter requirements" @("-m", "pip", "install", "-r", $LocalReqFile)
}
else {
    Invoke-Step "Installing compatible runtime helpers" @(
        "-m", "pip", "install",
        "numpy<2", "Pillow==9.5.0", "opencv-python==4.11.0.86", "scikit-image==0.24.0", "setuptools<82",
        "av", "imageio", "imageio-ffmpeg", "scipy", "tqdm", "matplotlib", "easydict"
    )
}

if (-not (Test-Path $WeightsDir)) {
    New-Item -ItemType Directory -Path $WeightsDir -Force | Out-Null
}

foreach ($Name in $WeightUrls.Keys) {
    $Target = Join-Path $WeightsDir $Name
    $NeedDownload = $true
    if (Test-Path $Target) {
        $NeedDownload = (Get-Item $Target).Length -lt $MinWeightBytes
    }

    if ($NeedDownload) {
        Write-Host ""
        Write-Host "[*] Downloading $Name" -ForegroundColor Cyan
        Write-Host $WeightUrls[$Name]
        Invoke-WebRequest -Uri $WeightUrls[$Name] -OutFile $Target -UseBasicParsing
    }
    else {
        Write-Host "[OK] Weight exists: $Target" -ForegroundColor Green
    }

    if (-not (Test-Path $Target) -or (Get-Item $Target).Length -lt $MinWeightBytes) {
        throw "Weight file is missing or incomplete: $Target"
    }
}

Invoke-Step "Verifying ProPainter runtime" @(
    "-c",
    "import torch, torchvision, cv2, imageio, numpy; from PIL import Image; import scipy, skimage; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('OK')"
)

Write-Host ""
Write-Host "[OK] ProPainter is ready." -ForegroundColor Green
Write-Host "Repository: $RepoDir"
Write-Host "Weights: $WeightsDir"
