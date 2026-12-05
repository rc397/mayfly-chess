@echo off
rem the TensorRT venv for chess\trtnet, kept apart from the main python
rem TensorRT 10 for CUDA 12 from PyPI (the driver needs r528 or later), onnx for the export, torch for the CPU only
rem   TRT_VENV  where to put it (default trt_venv in this folder)
setlocal
if "%TRT_VENV%"=="" set TRT_VENV=%~dp0trt_venv
if not exist "%TRT_VENV%\Scripts\python.exe" python -m venv "%TRT_VENV%" || exit /b 1
"%TRT_VENV%\Scripts\python.exe" -m pip install "tensorrt-cu12==10.16.1.11" numpy chess onnx || exit /b 1
"%TRT_VENV%\Scripts\python.exe" -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu || exit /b 1
echo venv ready: %TRT_VENV%
