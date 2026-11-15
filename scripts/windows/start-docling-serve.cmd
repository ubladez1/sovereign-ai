@echo off
setlocal EnableExtensions
title Docling Serve
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "[Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User')"`) do set "PATH=%%I"

set "UVICORN_HOST=127.0.0.1"
set "UVICORN_PORT=5001"
set "UVICORN_WORKERS=1"
REM DOCLING_DEVICE chosen after VENV (cuda, cpu fallback)
set "DOCLING_NUM_THREADS=4"
set "OMP_NUM_THREADS=4"
set "MKL_NUM_THREADS=4"
set "DOCLING_SERVE_LOAD_MODELS_AT_BOOT=false"
set "DOCLING_SERVE_LOG_FORMAT=json"
set "DOCLING_SERVE_ARTIFACTS_PATH="

set "LOGDIR=%LOCALAPPDATA%\AIStack\logs"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
set "VENV=%LOCALAPPDATA%\AIStack\docling-venv"
REM Prefer CUDA; fall back to CPU if torch cannot see a GPU.
set "DOCLING_DEVICE=cuda"
"%VENV%\Scripts\python.exe" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (
  echo CUDA not available, falling back to CPU
  echo CUDA not available, falling back to CPU >> "%LOGDIR%\docling-serve.log"
  set "DOCLING_DEVICE=cpu"
) else (
  set "DOCLING_DEVICE=cuda"
)

echo [%DATE% %TIME%] Starting Docling Serve >> "%LOGDIR%\docling-serve.log"
"%VENV%\Scripts\docling-serve.exe" run --host 127.0.0.1 --port 5001 >> "%LOGDIR%\docling-serve.log" 2>&1
echo [%DATE% %TIME%] Docling Serve exited with code %ERRORLEVEL% >> "%LOGDIR%\docling-serve.log"