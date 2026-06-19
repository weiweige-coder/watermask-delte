@echo off
setlocal
cd /d "%~dp0.."

set "PROJECT_ROOT=%CD%"
set "PYTHON_EXE="
if exist "%PROJECT_ROOT%\.build_venv\Scripts\python.exe" (
  "%PROJECT_ROOT%\.build_venv\Scripts\python.exe" -c "import sys" >nul 2>nul
  if not errorlevel 1 set "PYTHON_EXE=%PROJECT_ROOT%\.build_venv\Scripts\python.exe"
)

if not defined PYTHON_EXE (
  where python >nul 2>nul
  if not errorlevel 1 set "PYTHON_EXE=python"
)

if not defined PYTHON_EXE (
  where py >nul 2>nul
  if not errorlevel 1 set "PYTHON_EXE=py -3.12"
)

if not defined PYTHON_EXE (
  echo Python was not found.
  echo Install Python 3.12, then run this file again.
  pause
  exit /b 1
)

if not exist "%PROJECT_ROOT%\.build_venv\Scripts\python.exe" (
  echo Creating build virtual environment...
  %PYTHON_EXE% -m venv "%PROJECT_ROOT%\.build_venv"
  if errorlevel 1 (
    pause
    exit /b 1
  )
  set "PYTHON_EXE=%PROJECT_ROOT%\.build_venv\Scripts\python.exe"
)

echo Installing build dependencies...
"%PYTHON_EXE%" -m pip install --upgrade pip
if errorlevel 1 (
  pause
  exit /b 1
)
"%PYTHON_EXE%" -m pip install -r "%PROJECT_ROOT%\requirements.txt"
if errorlevel 1 (
  pause
  exit /b 1
)
"%PYTHON_EXE%" -m pip install -r "%PROJECT_ROOT%\requirements-build.txt"
if errorlevel 1 (
  pause
  exit /b 1
)

echo Building WatermarkCleaner.exe...
"%PYTHON_EXE%" -m PyInstaller --clean --noconfirm "%PROJECT_ROOT%\watermark_ui.spec"
if errorlevel 1 (
  pause
  exit /b 1
)

echo.
echo Done: %PROJECT_ROOT%\dist\WatermarkCleaner.exe
echo Double-click WatermarkCleaner.exe to start the local web UI.
pause
