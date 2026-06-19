@echo off
setlocal
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0download_lama_model.ps1"
if errorlevel 1 (
  echo.
  echo LaMA model download failed. Check the messages above.
  pause
  exit /b 1
)

echo.
echo LaMA model download finished.
pause
