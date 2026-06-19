@echo off
setlocal

echo This installs FFmpeg through winget if it is available.
where winget >nul 2>nul
if errorlevel 1 (
  echo winget was not found. Please install FFmpeg manually and put ffmpeg.exe into tools\ffmpeg.exe or PATH.
  pause
  exit /b 1
)

winget install --id Gyan.FFmpeg -e
pause
