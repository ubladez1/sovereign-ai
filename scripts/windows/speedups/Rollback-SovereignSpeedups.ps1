<#
.SYNOPSIS
  Undo the Sovereign speedups using a backup made by Invoke-SovereignSpeedups.ps1.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\speedups\Rollback-SovereignSpeedups.ps1
  ...Rollback-SovereignSpeedups.ps1 -BackupDir "$env:USERPROFILE\Documents\Sovereign AI\speedups\backups\20261206-101500"
  ...Rollback-SovereignSpeedups.ps1 -Only Config      # just drop sovereign_models.json / llama_profiles.json

  Restores: OLLAMA_* user variables, open-webui-data\lib (code, model config, llama profiles,
  router labels), launchers, and webui.db (RAG settings, model params, function code).
  The current webui.db is kept as webui.pre-rollback-<time>.db next to it.
  Pulled models and downloaded GGUFs are left in place unless -RemoveDownloads is given.
#>
[CmdletBinding()]
param(
    [string]$BackupDir,
    [ValidateSet('All','Config','Env','Lib','Launchers','Db')]
    [string]$Only = 'All',
    [switch]$RemoveDownloads
)

. (Join-Path $PSScriptRoot 'SpeedupsCommon.ps1')

if (-not $BackupDir) {
    $BackupDir = (Get-State)['last_backup']
    if (-not $BackupDir) { $BackupDir = (Get-ChildItem (Join-Path $script:Work 'backups') -Directory | Sort-Object Name | Select-Object -Last 1).FullName }
}
if (-not $BackupDir -or -not (Test-Path $BackupDir)) { throw 'No backup folder found. Pass -BackupDir.' }
Write-Step "Rollback from $BackupDir"

Get-Process -Name 'llama-server' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue

if ($Only -in @('All','Config')) {
    foreach ($f in @('sovereign_models.json', 'llama_profiles.json')) {
        $p = Join-Path $script:Lib $f
        $b = Join-Path $BackupDir "lib\$f"
        if (Test-Path $b) { Copy-Item $b $p -Force; Write-Info "restored $f" }
        elseif (Test-Path $p) { Remove-Item $p -Force; Write-Info "removed $f (defaults apply)" }
    }
}

if ($Only -in @('All','Env')) {
    $envFile = Join-Path $BackupDir 'ollama-env.json'
    if (Test-Path $envFile) {
        $envs = Get-Content $envFile -Raw | ConvertFrom-Json
        foreach ($p in $envs.PSObject.Properties) {
            $val = if ($null -eq $p.Value -or $p.Value -eq '') { $null } else { [string]$p.Value }
            [Environment]::SetEnvironmentVariable($p.Name, $val, 'User')
            Write-Info "$($p.Name) = $val"
        }
        $ctxFile = Join-Path $BackupDir 'ollama-app-ctx.txt'
        $appCtx = 0
        if (Test-Path $ctxFile) { $m = Select-String -Path $ctxFile -Pattern 'context_length: (\d+)' | Select-Object -First 1; if ($m) { $appCtx = [int]$m.Matches[0].Groups[1].Value } }
        Restart-Ollama -AppContext $appCtx
    }
}

$needOwui = $Only -in @('All','Lib','Launchers','Db')
if ($needOwui) { Stop-OpenWebUI }

if ($Only -in @('All','Lib')) {
    $b = Join-Path $BackupDir 'lib'
    if (Test-Path $b) {
        $keep = Join-Path $script:Work ("rollback-current-lib-" + (Get-Date -Format 'yyyyMMdd-HHmmss'))
        if (Test-Path $script:Lib) { Move-Item $script:Lib $keep; Write-Info "current lib moved to $keep" }
        Copy-Item $b $script:Lib -Recurse -Force
        Write-Info 'lib restored'
    }
}

if ($Only -in @('All','Launchers')) {
    Get-ChildItem (Join-Path $BackupDir 'launchers') -File -ErrorAction SilentlyContinue | ForEach-Object { Copy-Item $_.FullName (Join-Path $script:AIStack $_.Name) -Force; Write-Info "restored $($_.Name)" }
}

if ($Only -in @('All','Db')) {
    $b = Join-Path $BackupDir 'webui.db'
    if (Test-Path $b) {
        $cur = Join-Path $script:DataDir ("webui.pre-rollback-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.db')
        Copy-Item $script:Db $cur -Force
        foreach ($ext in @('-wal', '-shm')) { Remove-Item ($script:Db + $ext) -Force -ErrorAction SilentlyContinue }
        Copy-Item $b $script:Db -Force
        Write-Info "webui.db restored (previous copy: $cur)"
    }
}

if ($needOwui) { Start-OpenWebUI }

if ($RemoveDownloads) {
    foreach ($m in @((Get-State)['pulled'])) { if ($m) { & ollama rm $m; Write-Info "removed $m" } }
    if (Test-Path $script:ModelsDir) { Remove-Item $script:ModelsDir -Recurse -Force; Write-Info "removed $script:ModelsDir" }
    if (Test-Path $script:LlamaDir) { Remove-Item $script:LlamaDir -Recurse -Force; Write-Info "removed $script:LlamaDir" }
}
Write-Step 'Rollback finished'
Write-Info 'Modelfiles were never changed by the speedups; copies are in the backup folder for reference.'
