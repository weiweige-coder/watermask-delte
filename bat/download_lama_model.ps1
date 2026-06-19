$ErrorActionPreference = "Stop"

$lamaDir = Join-Path $env:USERPROFILE ".cache\torch\hub\checkpoints"
$lamaFile = Join-Path $lamaDir "big-lama.pt"
$lamaUrl = "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
$minModelBytes = 100MB

Write-Host "LaMA model download" -ForegroundColor Green
Write-Host "Target: $lamaFile"

if (-not (Test-Path $lamaDir)) {
    New-Item -ItemType Directory -Path $lamaDir -Force | Out-Null
}

$needDownload = $true
if (Test-Path $lamaFile) {
    $needDownload = (Get-Item $lamaFile).Length -lt $minModelBytes
}

if ($needDownload) {
    Write-Host "Downloading: $lamaUrl" -ForegroundColor Cyan
    Invoke-WebRequest -Uri $lamaUrl -OutFile $lamaFile -UseBasicParsing
}
else {
    Write-Host "LaMA model already exists: $lamaFile" -ForegroundColor Green
}

if (-not (Test-Path $lamaFile) -or (Get-Item $lamaFile).Length -lt $minModelBytes) {
    throw "LaMA model is missing or incomplete: $lamaFile"
}

Write-Host "[OK] LaMA model is ready." -ForegroundColor Green
