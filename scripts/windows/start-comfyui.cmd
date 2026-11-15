@echo off
setlocal EnableExtensions
title ComfyUI
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set "COMFY=%LOCALAPPDATA%\AIStack\ComfyUI"
set "LOGDIR=%LOCALAPPDATA%\AIStack\logs"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
cd /d "%COMFY%"
echo [%DATE% %TIME%] Starting ComfyUI >> "%LOGDIR%\comfyui.log"
"%COMFY%\.venv\Scripts\python.exe" main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch --preview-method auto >> "%LOGDIR%\comfyui.log" 2>&1
echo [%DATE% %TIME%] ComfyUI exited with code %ERRORLEVEL% >> "%LOGDIR%\comfyui.log"
