@echo off
setlocal
cd /d "%~dp0.."

if not exist ".build_venv\Scripts\python.exe" (
  echo .build_venv was not found. Run bat\install_lama_refine.bat first.
  pause
  exit /b 1
)

echo Installing CUDA PyTorch into .build_venv...
".build_venv\Scripts\python.exe" -m pip uninstall -y torch torchvision torchaudio
".build_venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
  echo cu128 failed, trying cu126...
  ".build_venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
)

".build_venv\Scripts\python.exe" -c "import torch; print('torch:', torch.__version__); print('cuda available:', torch.cuda.is_available()); print('cuda version:', torch.version.cuda); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
pause
