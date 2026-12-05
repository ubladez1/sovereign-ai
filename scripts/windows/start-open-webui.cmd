@echo off
setlocal EnableExtensions
set DOCLING_DO_OCR=false
set DOCLING_FORCE_OCR=false
set DOCLING_PARAMS={"do_ocr":false,"force_ocr":false}
title Open WebUI
for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "[Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User')"`) do set "PATH=%%I"

set "DATA_DIR=%USERPROFILE%\open-webui-data"
set "CONTENT_EXTRACTION_ENGINE=docling"
set "DOCLING_SERVER_URL=http://127.0.0.1:5001"
set "ENABLE_WEB_SEARCH=true"
set "WEB_SEARCH_ENGINE=duckduckgo"

set "LOGDIR=%LOCALAPPDATA%\AIStack\logs"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"

rem Open WebUI 0.13.5 needs C:\tmp on Windows (tempfile.mkdtemp(dir="/tmp")).
if not exist "C:\tmp" mkdir "C:\tmp"
rem Pinned: 0.13.5 migrated the DB, so older versions cannot open it; upgrade deliberately.
echo [%DATE% %TIME%] Starting Open WebUI >> "%LOGDIR%\open-webui.log"
uvx --python 3.11 open-webui==0.13.5 serve --host 127.0.0.1 --port 8080 >> "%LOGDIR%\open-webui.log" 2>&1
echo [%DATE% %TIME%] Open WebUI exited with code %ERRORLEVEL% >> "%LOGDIR%\open-webui.log"
