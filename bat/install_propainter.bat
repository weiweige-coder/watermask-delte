@echo off
setlocal
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_propainter.ps1"
if errorlevel 1 (
  echo.
  echo ProPainter setup failed. Check the messages above.
  pause
  exit /b 1
)

echo.
echo ProPainter setup finished.
pause
