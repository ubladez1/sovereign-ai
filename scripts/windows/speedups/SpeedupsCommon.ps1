# Shared helpers for Invoke-SovereignSpeedups.ps1 and Rollback-SovereignSpeedups.ps1 (dot-sourced).
# Nothing here writes to the Desktop. Reports and backups go to Documents\Sovereign AI\speedups.

$ErrorActionPreference = 'Stop'
$script:Repo      = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$script:Here      = $PSScriptRoot
$script:SovRoot   = if ($env:SOVEREIGN_ROOT) { $env:SOVEREIGN_ROOT } else { Join-Path $env:USERPROFILE 'Documents\Sovereign AI' }
$script:Work      = Join-Path $script:SovRoot 'speedups'
$script:DataDir   = if ($env:DATA_DIR) { $env:DATA_DIR } else { Join-Path $env:USERPROFILE 'open-webui-data' }
$script:Lib       = Join-Path $script:DataDir 'lib'
$script:Db        = Join-Path $script:DataDir 'webui.db'
$script:AIStack   = Join-Path $env:LOCALAPPDATA 'AIStack'
$script:ModelsDir = Join-Path $script:AIStack 'models'
$script:LlamaDir  = Join-Path $script:AIStack 'llama.cpp'
$script:StateFile = Join-Path $script:Work 'state.json'
$script:OllamaUrl = 'http://127.0.0.1:11434'
$script:OwuiUrl   = 'http://127.0.0.1:8080'
$script:QatTag    = 'gemma4:26b-a4b-it-qat'
$script:OllamaTarget = [version]'0.40.21'
$script:OllamaVars = @('OLLAMA_CONTEXT_LENGTH','OLLAMA_KV_CACHE_TYPE','OLLAMA_FLASH_ATTENTION','OLLAMA_MAX_LOADED_MODELS','OLLAMA_KEEP_ALIVE','OLLAMA_NUM_PARALLEL','OLLAMA_NUM_GPU')

New-Item -ItemType Directory -Force -Path $script:Work | Out-Null

function Write-Step([string]$msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan; Add-Content -Path (Join-Path $script:Work 'speedups.log') -Value "[$(Get-Date -Format s)] === $msg" }
function Write-Info([string]$msg) { Write-Host "  $msg"; Add-Content -Path (Join-Path $script:Work 'speedups.log') -Value "[$(Get-Date -Format s)] $msg" }
function Write-Human([string]$msg) { Write-Host "  [YOU] $msg" -ForegroundColor Yellow; Add-Content -Path (Join-Path $script:Work 'speedups.log') -Value "[$(Get-Date -Format s)] [YOU] $msg" }

function Get-State {
    # Windows PowerShell 5.1 has no -AsHashtable, so convert the top level by hand.
    $h = @{}
    if (Test-Path $script:StateFile) {
        $obj = Get-Content $script:StateFile -Raw | ConvertFrom-Json
        foreach ($p in $obj.PSObject.Properties) { $h[$p.Name] = $p.Value }
    }
    return $h
}
function Save-State($state) { $state | ConvertTo-Json -Depth 6 | Set-Content -Path $script:StateFile -Encoding UTF8 }
function Set-StateValue([string]$key, $value) { $s = Get-State; $s[$key] = $value; Save-State $s }

function Get-Python {
    # Returns a command array. Prefers the py launcher, then python, then uv-managed 3.11.
    foreach ($cand in @(@('py','-3'), @('python'))) {
        try { & $cand[0] @($cand | Select-Object -Skip 1) -c "import sys; sys.exit(0)" 2>$null; if ($LASTEXITCODE -eq 0) { return ,$cand } } catch {}
    }
    if (Get-Command uv -ErrorAction SilentlyContinue) { return ,@('uv','run','--python','3.11','--no-project','python') }
    throw 'No Python found. Install Python 3.11+ or uv.'
}
function Invoke-Py([string]$script, [string[]]$arguments, [string[]]$with = @()) {
    $py = Get-Python
    if ($with.Count -gt 0) {
        if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw "uv is needed to run $script with $($with -join ', ')" }
        $py = @('uv','run','--python','3.11','--no-project') + ($with | ForEach-Object { @('--with', $_) }) + @('python')
    }
    $exe = $py[0]; $pre = @($py | Select-Object -Skip 1)
    & $exe @pre (Join-Path $script:Here $script) @arguments
    if ($LASTEXITCODE -ne 0) { throw "$script $($arguments -join ' ') failed with exit code $LASTEXITCODE" }
}

function Invoke-Json([string]$method, [string]$url, $body = $null, [int]$timeout = 600) {
    $p = @{ Method = $method; Uri = $url; TimeoutSec = $timeout; ContentType = 'application/json' }
    if ($null -ne $body) { $p.Body = ($body | ConvertTo-Json -Depth 8 -Compress) }
    return Invoke-RestMethod @p
}

function Test-Ollama { try { Invoke-Json GET "$script:OllamaUrl/api/version" -timeout 5 | Out-Null; return $true } catch { return $false } }
function Get-OllamaVersion { try { return [version]((Invoke-Json GET "$script:OllamaUrl/api/version" -timeout 5).version -replace '-.*$','') } catch { return $null } }
function Get-OllamaModels { return @((Invoke-Json GET "$script:OllamaUrl/api/tags" -timeout 15).models | ForEach-Object { $_.name }) }

function Get-OllamaApp {
    foreach ($p in @((Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama app.exe'), 'C:\Program Files\Ollama\ollama app.exe')) { if (Test-Path $p) { return $p } }
    throw 'ollama app.exe not found'
}

function Restart-Ollama([int]$AppContext = 0) {
    Write-Info 'Restarting Ollama so new environment variables apply'
    foreach ($v in $script:OllamaVars) {
        $val = [Environment]::GetEnvironmentVariable($v, 'User')
        if ($null -ne $val -and $val -ne '') { Set-Item -Path "Env:$v" -Value $val } else { Remove-Item -Path "Env:$v" -ErrorAction SilentlyContinue }
    }
    Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -in @('ollama app','ollama','Ollama') } | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 3
    if ($AppContext -gt 0) { Invoke-Py 'llama_tools.py' @('ollama-app-ctx', '--value', "$AppContext") }
    Start-Process -FilePath (Get-OllamaApp)
    for ($i = 0; $i -lt 40; $i++) { Start-Sleep -Seconds 3; if (Test-Ollama) { Write-Info 'Ollama is up'; return } }
    throw 'Ollama did not come back within 2 minutes'
}

function Set-UserEnv([string]$name, [string]$value) {
    $cur = [Environment]::GetEnvironmentVariable($name, 'User')
    if ($cur -ne $value) { [Environment]::SetEnvironmentVariable($name, $value, 'User'); Write-Info "$name = $value (was '$cur')"; return $true }
    Write-Info "$name already $value"; return $false
}

function Get-OwuiPids {
    $pids = @()
    try { $pids += (Get-NetTCPConnection -LocalPort 8080 -State Listen -ErrorAction Stop).OwningProcess } catch {}
    $pids += (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'open-webui' -and $_.ProcessId -ne $PID }).ProcessId
    return @($pids | Where-Object { $_ } | Select-Object -Unique)
}
function Stop-OpenWebUI {
    Write-Info 'Stopping Open WebUI'
    schtasks /End /TN AIStack-OpenWebUI 2>$null | Out-Null
    foreach ($p in Get-OwuiPids) { Stop-Process -Id $p -Force -ErrorAction SilentlyContinue }
    for ($i = 0; $i -lt 20; $i++) { if (-not (Get-OwuiPids)) { return }; Start-Sleep -Seconds 1 }
    Write-Warning 'Some Open WebUI processes are still running'
}
function Start-OpenWebUI {
    Write-Info 'Starting Open WebUI'
    $task = Get-ScheduledTask -TaskName 'AIStack-OpenWebUI' -ErrorAction SilentlyContinue
    if ($task) { Start-ScheduledTask -TaskName 'AIStack-OpenWebUI' }
    else { Start-Process wscript.exe -ArgumentList "`"$(Join-Path $script:AIStack 'start-open-webui-hidden.vbs')`"" }
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 3
        try { $h = Invoke-Json GET "$script:OwuiUrl/health" -timeout 5; if ($h.status) { Write-Info 'Open WebUI is healthy'; return } } catch {}
    }
    throw 'Open WebUI did not report healthy within 4.5 minutes (check %LOCALAPPDATA%\AIStack\logs\open-webui.log)'
}

function Get-ModelGpuPct([string]$model) {
    $ps = Invoke-Json GET "$script:OllamaUrl/api/ps" -timeout 10
    $m = $ps.models | Where-Object { $_.name -eq $model } | Select-Object -First 1
    if (-not $m -or -not $m.size) { return $null }
    return [math]::Round(100.0 * $m.size_vram / $m.size, 1)
}
function Invoke-Warm([string]$model) {
    # The first load after an Ollama restart sometimes fails with "CUDA error: shared object initialization failed"; retry.
    for ($i = 1; $i -le 4; $i++) {
        try { Invoke-Json POST "$script:OllamaUrl/api/generate" @{ model = $model; prompt = 'Say OK.'; stream = $false; keep_alive = '10m'; options = @{ num_predict = 4 } } -timeout 900 | Out-Null; return }
        catch { if ($i -eq 4) { throw }; Write-Info "Load of $model failed (attempt $i): $($_.ErrorDetails.Message) - retrying in 15 s"; Start-Sleep -Seconds 15 }
    }
}
function Invoke-Unload([string]$model) {
    try { Invoke-Json POST "$script:OllamaUrl/api/generate" @{ model = $model; prompt = ''; keep_alive = 0; stream = $false } -timeout 60 | Out-Null } catch {}
}
function Invoke-Pull([string]$model) {
    if ((Get-OllamaModels) -contains $model -or (Get-OllamaModels) -contains "$model`:latest") { Write-Info "$model already installed"; return $false }
    Write-Info "Pulling $model (this can take a while)"
    $plog = Join-Path $script:Work 'pull.log'
    cmd /c "ollama pull $model >> `"$plog`" 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "ollama pull $model failed (see $plog)" }
    $s = Get-State; $pulled = @($s['pulled']) + $model | Where-Object { $_ } | Select-Object -Unique; $s['pulled'] = $pulled; Save-State $s
    return $true
}

function Get-FileResumable([string]$url, [string]$dest, [long]$expectedSize = 0) {
    New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
    if ((Test-Path $dest) -and $expectedSize -gt 0 -and (Get-Item $dest).Length -eq $expectedSize) { Write-Info "Already downloaded: $dest"; return }
    Write-Info "Downloading $url"
    & curl.exe -L --fail --retry 5 -C - -o $dest $url
    if ($LASTEXITCODE -ne 0) { throw "download failed: $url" }
    if ($expectedSize -gt 0 -and (Get-Item $dest).Length -ne $expectedSize) { throw "size mismatch for $dest" }
}
