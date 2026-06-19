@echo off
setlocal

echo This opens NVIDIA driver and CUDA download pages.
echo Install/update the GPU driver first. CUDA Toolkit is usually optional for PyTorch wheels.
start "" "https://www.nvidia.com/Download/index.aspx"
start "" "https://developer.nvidia.com/cuda-downloads"
pause
