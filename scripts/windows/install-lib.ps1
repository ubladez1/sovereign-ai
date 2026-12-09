# Copy engine modules and ComfyUI workflows into the local Open WebUI lib folder.
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\install-lib.ps1

$ErrorActionPreference = 'Stop'
$Repo = Resolve-Path (Join-Path $PSScriptRoot '..\..')
$Data = if ($env:DATA_DIR) { $env:DATA_DIR } elseif ($env:OPEN_WEBUI_DATA_DIR) { $env:OPEN_WEBUI_DATA_DIR } else { Join-Path $env:USERPROFILE 'open-webui-data' }
$Lib = Join-Path $Data 'lib'
New-Item -ItemType Directory -Force -Path $Lib | Out-Null

Get-ChildItem (Join-Path $Repo 'lib') -File | ForEach-Object {
    Copy-Item $_.FullName -Destination (Join-Path $Lib $_.Name) -Force
}
# Prefer the Functions copies of the pipes (same content, kept next to the import docs).
Copy-Item (Join-Path $Repo 'openwebui\functions\sovereign_pipe.py') (Join-Path $Lib 'sovereign_pipe.py') -Force
Copy-Item (Join-Path $Repo 'openwebui\functions\long_document_pipe.py') (Join-Path $Lib 'long_document_pipe.py') -Force
Copy-Item (Join-Path $Repo 'comfyui\flux_schnell_api.json') (Join-Path $Lib 'flux_schnell_api.json') -Force
Copy-Item (Join-Path $Repo 'comfyui\flux_schnell_nodes.json') (Join-Path $Lib 'flux_schnell_nodes.json') -Force

Write-Host "Installed engine files to $Lib"
Write-Host "Next: in Open WebUI, open Admin > Functions, and import or paste:"
Write-Host "  openwebui\functions\sovereign_pipe.py"
Write-Host "  openwebui\functions\long_document_pipe.py"
Write-Host "Optional: Sovereign AI Bot Mode (sai_bot.py) is in $Lib; run scripts\windows\install-bot.ps1 to set it up."
