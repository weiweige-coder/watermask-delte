@echo off
setlocal
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_lama_refine.ps1"
if errorlevel 1 (
  echo.
  echo LaMA refine environment setup failed. Check the messages above.
  pause
  exit /b 1
)

echo.
echo LaMA refine environment setup finished.
echo If the model is not downloaded yet, run:
echo   download_lama_model.bat
pause
