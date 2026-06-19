@echo off
setlocal
cd /d "%~dp0"

set "PROJECT_ROOT=%CD%"
set "PYTHON_EXE=%PROJECT_ROOT%\.build_venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
  echo Environment is not installed yet.
  echo Run INSTALL.bat first.
  echo.
  pause
  exit /b 1
)

"%PYTHON_EXE%" -c "import cv2, numpy, imageio_ffmpeg" >nul 2>nul
if errorlevel 1 (
  echo Python dependencies are missing or incomplete.
  echo Run INSTALL.bat again.
  echo.
  pause
  exit /b 1
)

set "UI_ARGS="
if /I "%~1"=="lan" set "UI_ARGS=--host 0.0.0.0"
if /I "%~1"=="router" set "UI_ARGS=--host 0.0.0.0"
if /I "%~1"=="local" set "UI_ARGS=--host 127.0.0.1"

"%PYTHON_EXE%" "%PROJECT_ROOT%\watermark_ui.py" %UI_ARGS%
pause
