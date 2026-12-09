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
rem RAG defaults (first boot only; afterwards the Admin UI / database values win).
rem Nomic embeddings expect these prefixes. Reranker is IBM Granite r2 (Apache 2.0).
set "RAG_EMBEDDING_ENGINE=ollama"
set "RAG_EMBEDDING_MODEL=nomic-embed-text"
set "RAG_EMBEDDING_QUERY_PREFIX=search_query: "
set "RAG_EMBEDDING_CONTENT_PREFIX=search_document: "
set "ENABLE_RAG_HYBRID_SEARCH=true"
set "RAG_RERANKING_MODEL=ibm-granite/granite-embedding-reranker-english-r2"
set "RAG_TOP_K=30"
set "RAG_TOP_K_RERANKER=5"
set "RAG_TEXT_SPLITTER=token"
set "CHUNK_SIZE=768"
set "CHUNK_OVERLAP=96"

rem Sovereign AI Bot Mode routines (docs/BOT.md): API keys may only call chat completions.
rem These are persistent settings: they apply on first boot only. On an existing install
rem set them in Settings > Authentication (API Keys on, Endpoint Restrictions on).
set "ENABLE_API_KEYS=true"
set "ENABLE_API_KEYS_ENDPOINT_RESTRICTIONS=true"
set "API_KEYS_ALLOWED_ENDPOINTS=/api/chat/completions,/api/v1/chat/completions"

set "LOGDIR=%LOCALAPPDATA%\AIStack\logs"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"

rem Open WebUI 0.13.5 needs C:\tmp on Windows (tempfile.mkdtemp(dir="/tmp")).
if not exist "C:\tmp" mkdir "C:\tmp"
rem Pinned: 0.13.5 migrated the DB, so older versions cannot open it; upgrade deliberately.
echo [%DATE% %TIME%] Starting Open WebUI >> "%LOGDIR%\open-webui.log"
uvx --python 3.11 open-webui==0.13.5 serve --host 127.0.0.1 --port 8080 >> "%LOGDIR%\open-webui.log" 2>&1
echo [%DATE% %TIME%] Open WebUI exited with code %ERRORLEVEL% >> "%LOGDIR%\open-webui.log"
