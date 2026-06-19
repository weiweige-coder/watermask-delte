@echo off
setlocal
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0bat\install_all_models.ps1"
if errorlevel 1 (
  echo.
  echo Full install failed. Check the messages above.
  pause
  exit /b 1
)

echo.
echo Full install finished. You can now run START.bat.
echo If you have an NVIDIA GPU, run bat\install_pytorch_cuda.bat for better speed.
pause
