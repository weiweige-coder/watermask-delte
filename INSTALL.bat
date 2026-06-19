@echo off
setlocal
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0bat\install_core.ps1"
if errorlevel 1 (
  echo.
  echo Install failed. Check the messages above.
  pause
  exit /b 1
)

echo.
echo Install finished. You can now run START.bat.
pause
