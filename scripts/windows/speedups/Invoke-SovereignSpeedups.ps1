<#
.SYNOPSIS
  Apply the 10 Sovereign AI speedups (research of 5 Dec 2026) on the RTX 5080 PC. Idempotent.

.DESCRIPTION
  Run from the repo clone, in a normal (non-admin) PowerShell window:
    powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\speedups\Invoke-SovereignSpeedups.ps1            # all core steps
    powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\speedups\Invoke-SovereignSpeedups.ps1 -Step Mtp  # one step

  Steps (in order for -Step All):
    Preflight   Ollama reachable, version check (0.40.21 update is a tray action: human), disk space
    Backup      webui.db, open-webui-data\lib, launchers, OLLAMA_* user variables, every Modelfile
    Baseline    bench.py: eval_count/eval_duration on a fixed prompt set per model + ollama ps
    InstallCode new router, agent loop, model config into open-webui-data\lib; function code in webui.db
    PullQat     ollama pull gemma4:26b-a4b-it-qat (+ nomic-embed-text); switch only if 100% GPU
    Context     OLLAMA_CONTEXT_LENGTH=16384 and num_ctx 16384 in Open WebUI model params
    KvAB        benchmark KV cache f16 vs q8_0; keep q8_0 unless it is >10% slower
    Rag         hybrid search, nomic-embed-text, Granite reranker r2, Top K 30, rerank 5, chunk 768/96
    Router      export your chats for labeling; if labels exist, evaluate and install them
    ABModels    pull muse-glimmer and gpt-oss:20b; A/B on fixed vision + agent prompts
    After       rerun the benchmark and print the before/after table
  Opt-in steps (not in All; need -Step):
    LlamaCpp    download llama.cpp (CUDA build) into %LOCALAPPDATA%\AIStack\llama.cpp
    Lightning   llama-server profile for Lightning with --n-cpu-moe tuning (-Enable to switch the agent route)
    Mtp         Gemma QAT GGUF + MTP drafter benchmark vs Ollama (-Enable to make it the main backend)

  Rollback: .\scripts\windows\speedups\Rollback-SovereignSpeedups.ps1
#>
[CmdletBinding()]
param(
    [ValidateSet('All','Preflight','Backup','Baseline','InstallCode','PullQat','Context','KvAB','Rag','Router','ABModels','After','LlamaCpp','Lightning','Mtp','RestartOllama')]
    [string]$Step = 'All',
    [switch]$Force,          # redo Baseline even if one exists
    [switch]$Enable,         # Lightning / Mtp: switch the live config to the new backend after benchmarking
    [switch]$SkipCandidates, # ABModels: do not pull muse-glimmer / gpt-oss:20b
    [switch]$NonInteractive, # never pause for a human step
    [switch]$SetupOnly       # ABModels / Lightning / Mtp: download and install only; no benchmarks, nothing enabled
)

. (Join-Path $PSScriptRoot 'SpeedupsCommon.ps1')

function Pause-Human([string]$msg) {
    Write-Human $msg
    if (-not $NonInteractive) { Read-Host '  Press Enter when done (or Ctrl+C to stop)' | Out-Null }
}

function Step-Preflight {
    Write-Step 'Preflight'
    if (-not (Test-Ollama)) { Pause-Human 'Ollama is not running. Start it from the Start menu (tray icon).' }
    if (-not (Test-Ollama)) { throw 'Ollama is not reachable at 127.0.0.1:11434' }
    $v = Get-OllamaVersion
    Write-Info "Ollama version: $v"
    if ($v -and $v -lt $script:OllamaTarget) {
        Pause-Human "Update Ollama to $($script:OllamaTarget): right-click the Ollama tray icon > 'Restart to update' (or install OllamaSetup.exe v0.40.21 from github.com/ollama/ollama/releases). Then wait for the tray icon to return."
        Write-Info "Ollama version now: $(Get-OllamaVersion)"
    }
    $free = [math]::Round((Get-PSDrive C).Free / 1GB, 1)
    Write-Info "Free space on C: $free GB (core steps ~51 GB; with Mtp/Lightning opt-ins up to ~86 GB)"
    if ($free -lt 60) { Write-Warning 'Less than 60 GB free. Consider skipping ABModels or the llama.cpp opt-ins.' }
    try { & nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | ForEach-Object { Write-Info "GPU: $_" } } catch { Write-Warning 'nvidia-smi not found' }
}

function Step-Backup {
    Write-Step 'Backup'
    $prev = (Get-State)['last_backup']
    if ($prev -and (Test-Path $prev) -and -not $Force) {
        # Keep the first (pre-change) backup as the rollback point; later runs would capture changed files.
        $ctxTxt = Join-Path $prev 'ollama-app-ctx.txt'
        if (-not (Test-Path $ctxTxt) -and (Test-Path (Join-Path $env:LOCALAPPDATA 'Ollama\db.sqlite'))) { Invoke-Py 'llama_tools.py' @('ollama-app-ctx') | Set-Content $ctxTxt -Encoding UTF8 }
        Write-Info "Using the existing pre-change backup $prev (use -Force for a new one)"
        return
    }
    $dir = Join-Path $script:Work ("backups\" + (Get-Date -Format 'yyyyMMdd-HHmmss'))
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    if (Test-Path $script:Db) { Invoke-Py 'owui_settings.py' @('backup', '--db', $script:Db); Get-ChildItem (Join-Path $script:Work 'backups') -Filter 'webui-*.db' | Sort-Object LastWriteTime | Select-Object -Last 1 | Move-Item -Destination (Join-Path $dir 'webui.db') }
    if (Test-Path $script:Lib) { Copy-Item $script:Lib (Join-Path $dir 'lib') -Recurse -Force }
    New-Item -ItemType Directory -Force -Path (Join-Path $dir 'launchers') | Out-Null
    Get-ChildItem (Join-Path $script:AIStack '*') -Include 'start-*.cmd','start-*.vbs' -ErrorAction SilentlyContinue | Copy-Item -Destination (Join-Path $dir 'launchers') -Force
    $envs = @{}; foreach ($v in $script:OllamaVars) { $envs[$v] = [Environment]::GetEnvironmentVariable($v, 'User') }
    $envs | ConvertTo-Json | Set-Content (Join-Path $dir 'ollama-env.json') -Encoding UTF8
    $appDb = Join-Path $env:LOCALAPPDATA 'Ollama\db.sqlite'
    if (Test-Path $appDb) { Invoke-Py 'llama_tools.py' @('ollama-app-ctx') | Set-Content (Join-Path $dir 'ollama-app-ctx.txt') -Encoding UTF8 }
    $mf = Join-Path $dir 'modelfiles'; New-Item -ItemType Directory -Force -Path $mf | Out-Null
    foreach ($m in Get-OllamaModels) { & ollama show --modelfile $m | Set-Content (Join-Path $mf (($m -replace '[:/\\]', '_') + '.Modelfile')) -Encoding UTF8 }
    Set-StateValue 'last_backup' $dir
    Write-Info "Backup saved to $dir"
}

function Step-Baseline {
    Write-Step 'Baseline benchmark'
    $s = Get-State
    if ($s['baseline'] -and (Test-Path $s['baseline']) -and -not $Force) { Write-Info "Baseline exists: $($s['baseline']) (use -Force to redo)"; return }
    Restart-Ollama   # start Ollama with the user's saved OLLAMA_* variables, as at logon
    $out = Join-Path $script:Work ("bench\bench-before-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.json')
    Invoke-Py 'bench.py' @('run', '--label', 'before', '--unload', '--out', $out)
    Set-StateValue 'baseline' $out
}

function Step-InstallCode {
    Write-Step 'Install router, agent loop and model config'
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $script:Repo 'scripts\windows\install-lib.ps1')
    if ($LASTEXITCODE -ne 0) { throw 'install-lib.ps1 failed' }
    # Launcher with RAG defaults (backed up in Step-Backup).
    $launcher = Join-Path $script:AIStack 'start-open-webui.cmd'
    if (Test-Path $launcher) { Copy-Item (Join-Path $script:Repo 'scripts\windows\start-open-webui.cmd') $launcher -Force; Write-Info "Updated $launcher" }
    Stop-OpenWebUI
    Invoke-Py 'owui_settings.py' @('update-functions', '--db', $script:Db, '--files', (Join-Path $script:Repo 'openwebui\functions\sovereign_pipe.py'), (Join-Path $script:Repo 'openwebui\functions\long_document_pipe.py'))
    Start-OpenWebUI
    Write-Info 'The router loads all-MiniLM-L6-v2 on CPU inside Open WebUI (about 90 MB, downloaded once if not cached). If it cannot load, the old Bolt router is used.'
}

function Step-PullQat {
    Write-Step 'Gemma QAT (fits fully on the 16 GB GPU)'
    Invoke-Pull $script:QatTag | Out-Null
    Invoke-Pull 'nomic-embed-text' | Out-Null
    foreach ($m in Get-OllamaModels) { Invoke-Unload $m }
    Invoke-Warm $script:QatTag
    $gpu = Get-ModelGpuPct $script:QatTag
    Write-Info "ollama ps: $script:QatTag on GPU $gpu%"
    & ollama ps
    $caps = (Invoke-Json POST "$script:OllamaUrl/api/show" @{ model = $script:QatTag }).capabilities
    Write-Info "capabilities: $($caps -join ', ')"
    if ($gpu -ge 100) {
        $pairs = @("main=$script:QatTag")
        if ($caps -notcontains 'vision') { $pairs += 'vision=nemotron-3.5-bolt:e4b'; Write-Info 'QAT tag has no vision; images go to Bolt.' }
        Invoke-Py 'llama_tools.py' (@('set-config') + $pairs)
        Set-StateValue 'qat_switched' $true
    } else {
        Write-Warning "QAT is only $gpu% on GPU; main model NOT switched. Close other GPU apps (ComfyUI, games) and rerun -Step PullQat."
    }
}

function Step-Context {
    Write-Step 'Context 16384'
    Set-UserEnv 'OLLAMA_CONTEXT_LENGTH' '16384' | Out-Null
    # The Ollama app's Context length slider overrides the variable, so set it too (app closed meanwhile).
    Restart-Ollama -AppContext 16384
    Stop-OpenWebUI
    $models = (@($script:QatTag, 'nemotron-3.5-lightning:latest', 'nemotron-3.5-bolt:e4b') -join ',')
    Invoke-Py 'owui_settings.py' @('set-ctx', '--db', $script:Db, '--num-ctx', '16384', '--models', $models)
    Start-OpenWebUI
    $main = if ((Get-State)['qat_switched']) { $script:QatTag } else { 'gemma4:26b-a4b-it-qat' }
    Invoke-Warm $main
    & ollama ps
    Write-Info 'Check the CONTEXT column above reads 16384.'
}

function Step-KvAB {
    Write-Step 'KV cache A/B (f16 vs q8_0)'
    $main = if ((Get-State)['qat_switched']) { $script:QatTag } else { 'gemma4:26b-a4b-it-qat' }
    Set-UserEnv 'OLLAMA_FLASH_ATTENTION' '1' | Out-Null
    $files = @{}
    foreach ($kv in @('f16', 'q8_0')) {
        Set-UserEnv 'OLLAMA_KV_CACHE_TYPE' $kv | Out-Null
        Restart-Ollama
        $out = Join-Path $script:Work ("bench\bench-kv-$kv-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.json')
        Invoke-Py 'bench.py' @('run', '--label', "kv-$kv", '--models', $main, '--unload', '--out', $out)
        $files[$kv] = $out
    }
    $f16 = (Get-Content $files['f16'] -Raw | ConvertFrom-Json).results[0].tok_s_mean
    $q8 = (Get-Content $files['q8_0'] -Raw | ConvertFrom-Json).results[0].tok_s_mean
    Write-Info "f16: $f16 tok/s   q8_0: $q8 tok/s"
    if ($q8 -and $f16 -and $q8 -lt 0.9 * $f16) {
        Write-Info 'q8_0 is more than 10% slower: reverting to f16'
        Set-UserEnv 'OLLAMA_KV_CACHE_TYPE' 'f16' | Out-Null
        Restart-Ollama
    } else { Write-Info 'Keeping q8_0 (never q4_0 globally).' }
    Set-StateValue 'kv_files' @($files['f16'], $files['q8_0'])
}

function Step-Rag {
    Write-Step 'Open WebUI RAG settings'
    Invoke-Pull 'nomic-embed-text' | Out-Null
    if ($env:OPEN_WEBUI_API_KEY) {
        Invoke-Py 'owui_settings.py' @('apply-rag', '--db', $script:Db)
    } else {
        Write-Info 'No OPEN_WEBUI_API_KEY in this session: writing settings to webui.db (backup first) with Open WebUI stopped.'
        Stop-OpenWebUI
        Invoke-Py 'owui_settings.py' @('apply-rag', '--db', $script:Db)
        Start-OpenWebUI
    }
    Invoke-Py 'owui_settings.py' @('show', '--db', $script:Db)
    Write-Human 'Open Admin > Settings > Documents, confirm the values, then click "Reindex Knowledge Base Vectors" (needed after changing the embedding model and chunking). The Granite reranker (~600 MB) downloads on first use.'
}

function Step-Router {
    Write-Step 'Router labels and evaluation'
    $labels = Join-Path $script:Work 'router\labels.jsonl'
    if (-not (Test-Path $labels)) {
        Invoke-Py 'router_eval.py' @('export', '--db', $script:Db, '--out', $labels, '--limit', '400')
        Write-Human "Label 200-400 turns: open $labels and set each `"route`" (chat quick web agent image files summary glossary check vision). Then rerun -Step Router."
        return
    }
    $n = @(Get-Content $labels | Where-Object { $_ -match '"route": "(chat|quick|web|agent|image|files|summary|glossary|check|vision)"' }).Count
    if ($n -lt 50 -and -not (Test-Path (Join-Path $script:Work 'router\heldout.jsonl'))) { Write-Human "Only $n labeled turns in $labels. Label more (200+ is the target), then rerun -Step Router."; return }
    $evalArgs = @('eval', '--labels', $labels, '--bolt')
    $heldout = Join-Path $script:Work 'router\heldout.jsonl'
    if (Test-Path $heldout) { $evalArgs += @('--test', $heldout) }
    Invoke-Py 'router_eval.py' $evalArgs @('sentence-transformers') | Tee-Object -FilePath (Join-Path $script:Work 'router\eval.txt')
    Invoke-Py 'router_eval.py' @('install', '--labels', $labels)
}

function Step-ABModels {
    Write-Step 'A/B: muse-glimmer and gpt-oss:20b'
    $args2 = @()
    if (-not $SkipCandidates) { $args2 += '--pull' }
    if ($SetupOnly) {
        foreach ($m in @('muse-glimmer', 'gpt-oss:20b')) { Invoke-Pull $m | Out-Null }
        Write-Info 'Candidates pulled; A/B not run (-SetupOnly). Run -Step ABModels later on a quiet GPU.'
        return
    }
    $main = if ((Get-State)['qat_switched']) { $script:QatTag } else { 'gemma4:26b-a4b-it-qat' }
    Invoke-Py 'ab_models.py' (@('--models', "$main,muse-glimmer,gpt-oss:20b") + $args2)
    Write-Info 'Scores are a smoke test. Read the saved answers before switching any model.'
}

function Step-After {
    Write-Step 'After benchmark'
    $s = Get-State
    $main = if ($s['qat_switched']) { $script:QatTag } else { 'gemma4:26b-a4b-it-qat' }
    $out = Join-Path $script:Work ("bench\bench-after-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.json')
    Invoke-Py 'bench.py' @('run', '--label', 'after', '--models', "gemma4:26b,$main,nemotron-3.5-lightning:latest,nemotron-3.5-bolt:e4b", '--unload', '--out', $out)
    Set-StateValue 'after' $out
    $files = @($s['baseline'], $out) | Where-Object { $_ -and (Test-Path $_) }
    if ($s['mtp_bench'] -and (Test-Path $s['mtp_bench'])) { $files += $s['mtp_bench'] }
    $table = Join-Path $script:Work 'before-after.md'
    Invoke-Py 'bench.py' (@('compare') + $files) | Tee-Object -FilePath $table
    $ev = Join-Path $script:Work 'router\eval.txt'
    if (Test-Path $ev) { Add-Content $table "`n## Router (labeled test split)`n"; Get-Content $ev | ForEach-Object { Add-Content $table "    $_" } }
    Write-Info "Table saved to $table"
}

function Get-LlamaServer {
    $exe = Get-ChildItem $script:LlamaDir -Recurse -Filter 'llama-server.exe' -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
    if ($exe) { return $exe.FullName }
    return $null
}

function Step-LlamaCpp {
    Write-Step 'llama.cpp (CUDA) for llama-server'
    if (Get-LlamaServer) { Write-Info "Already installed: $(Get-LlamaServer)"; return }
    $rel = Invoke-RestMethod 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10' -Headers @{ 'User-Agent' = 'sovereign-speedups' }
    $pick = $null
    foreach ($r in $rel) {
        $bin = $r.assets | Where-Object { $_.name -match '^llama-b\d+-bin-win-cuda-13\.\d+-x64\.zip$' } | Select-Object -First 1
        $rt = $r.assets | Where-Object { $_.name -match '^cudart-llama-bin-win-cuda-13\.\d+-x64\.zip$' } | Select-Object -First 1
        if ($bin -and $rt) { $pick = @{ tag = $r.tag_name; bin = $bin; rt = $rt }; break }
    }
    if (-not $pick) { throw 'No Windows CUDA 13.x x64 build found in the latest llama.cpp releases' }
    $dest = Join-Path $script:LlamaDir $pick.tag
    foreach ($a in @($pick.bin, $pick.rt)) {
        $zip = Join-Path $script:LlamaDir $a.name
        Get-FileResumable $a.browser_download_url $zip $a.size
        Expand-Archive -Path $zip -DestinationPath $dest -Force
        Remove-Item $zip -Force
    }
    $exe = Get-LlamaServer
    & $exe --version
    if ($LASTEXITCODE -ne 0) { Write-Warning 'llama-server failed to start. If the driver is older than CUDA 13, update the NVIDIA driver or use the cuda-12.4 build.' }
    Set-StateValue 'llama_server' $exe
}

function Step-Lightning {
    Write-Step 'Lightning on llama-server with expert offload'
    $exe = Get-LlamaServer; if (-not $exe) { Step-LlamaCpp; $exe = Get-LlamaServer }
    $py = Get-Python
    $blob = (& $py[0] @($py | Select-Object -Skip 1) (Join-Path $script:Here 'llama_tools.py') ollama-blob --model 'nemotron-3.5-lightning:latest') | Select-Object -Last 1
    $model = $null
    if ($SetupOnly) {
        if ($blob -and (Test-Path $blob)) {
            Write-Info "Load-checking the GGUF already in Ollama's store: $blob"
            try { Invoke-Py 'llama_tools.py' @('setup-profile', '--name', 'lightning', '--exe', $exe, '--model', $blob, '--load-check'); $model = $blob }
            catch { Write-Warning "Ollama blob did not load in llama-server ($_). Downloading the ggml-org GGUF instead." }
        }
        if (-not $model) {
            $model = Join-Path $script:ModelsDir 'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf'
            Get-FileResumable 'https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF/resolve/main/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf' $model 18898091616
            Invoke-Py 'llama_tools.py' @('setup-profile', '--name', 'lightning', '--exe', $exe, '--model', $model, '--load-check')
        }
        Set-StateValue 'lightning_model' $model
        Write-Info 'Provisional (untuned) Lightning profile saved; NOT enabled. Tune later: -Step Lightning (then -Enable if it wins).'
        return
    }
    if ($blob -and (Test-Path $blob)) {
        Write-Info "Trying the GGUF already in Ollama's store: $blob"
        try { Invoke-Py 'llama_tools.py' @('tune-lightning', '--exe', $exe, '--model', $blob); $model = $blob } catch { Write-Warning "Ollama blob did not load in llama-server ($_). Downloading the ggml-org GGUF instead." }
    }
    if (-not $model) {
        $model = Join-Path $script:ModelsDir 'NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf'
        Get-FileResumable 'https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF/resolve/main/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf' $model 18898091616
        Invoke-Py 'llama_tools.py' @('tune-lightning', '--exe', $exe, '--model', $model)
    }
    if ($Enable) {
        Invoke-Py 'llama_tools.py' @('set-config', 'backend_lightning=llama_server:lightning', 'agent=nemotron-3.5-lightning:latest')
        Write-Info 'Agent-route turns now use Lightning on llama-server (started per job, stopped after).'
    } else { Write-Info 'Profile saved but not enabled. Rerun with -Step Lightning -Enable to route agent jobs to it.' }
}

function Step-Mtp {
    Write-Step 'Gemma MTP drafter (llama-server) vs Ollama'
    $exe = Get-LlamaServer; if (-not $exe) { Step-LlamaCpp; $exe = Get-LlamaServer }
    $base = 'https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/resolve/main'
    $gguf = Join-Path $script:ModelsDir 'gemma-4-26B_q4_0-it.gguf'
    $mmproj = Join-Path $script:ModelsDir 'gemma-4-26B-it-mmproj.gguf'
    $draft = Join-Path $script:ModelsDir 'mtp-gemma-4-26B-A4B-it-Q8_0.gguf'
    Get-FileResumable "$base/gemma-4-26B_q4_0-it.gguf" $gguf 14439363584
    Get-FileResumable "$base/gemma-4-26B-it-mmproj.gguf" $mmproj 1194828160
    # GGUF conversion of google/gemma-4-26B-A4B-it-assistant (Google publishes it as safetensors only).
    Get-FileResumable 'https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf' $draft 461766816
    if ($SetupOnly) {
        Invoke-Py 'llama_tools.py' @('setup-profile', '--name', 'gemma_mtp', '--exe', $exe, '--model', $gguf, '--draft', $draft, '--mmproj', $mmproj)
        Write-Info 'Gemma QAT + MTP files downloaded; provisional profile saved; NOT enabled. Benchmark later: -Step Mtp.'
        return
    }
    Invoke-Py 'llama_tools.py' @('bench-mtp', '--exe', $exe, '--model', $gguf, '--draft', $draft, '--mmproj', $mmproj)
    # Same prompts through the winning profile, saved in bench.py format for the before/after table.
    $prof = Get-Content (Join-Path $script:Lib 'llama_profiles.json') -Raw | ConvertFrom-Json
    $p = $prof.gemma_mtp
    $proc = Start-Process -FilePath $p.exe -ArgumentList (@($p.args) + @('--host', '127.0.0.1', '--port', "$($p.port)")) -WindowStyle Hidden -PassThru
    try {
        for ($i = 0; $i -lt 150; $i++) { Start-Sleep -Seconds 2; try { Invoke-RestMethod "http://127.0.0.1:$($p.port)/health" -TimeoutSec 2 | Out-Null; break } catch {} }
        $out = Join-Path $script:Work ("bench\bench-mtp-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.json')
        Invoke-Py 'bench.py' @('run', '--label', 'llama-mtp', '--openai-url', "http://127.0.0.1:$($p.port)", '--name', 'gemma4 QAT + MTP (llama-server)', '--out', $out)
        Set-StateValue 'mtp_bench' $out
    } finally { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
    if ($Enable) {
        Invoke-Py 'llama_tools.py' @('set-config', 'backend_main=llama_server:gemma_mtp')
        Write-Info 'Sovereign main model now runs on llama-server with MTP. Undo: python llama_tools.py set-config backend_main=ollama'
    } else { Write-Info 'Opt-in profile saved. Compare the tok/s with the Ollama QAT row, then rerun -Step Mtp -Enable if it wins.' }
}

function Step-RestartOllama {
    Write-Step 'Restart Ollama with the saved user environment'
    Restart-Ollama
    & ollama ps
}

$core = @('Preflight','Backup','Baseline','InstallCode','PullQat','Context','KvAB','Rag','Router','ABModels','After')
$steps = if ($Step -eq 'All') { $core } else { @($Step) }
if ($Step -ne 'All' -and $Step -notin @('Preflight','Backup','Baseline','After','Router','RestartOllama') -and -not (Get-State)['last_backup']) {
    Write-Info 'No backup yet: running Backup first.'
    Step-Backup
}
foreach ($s in $steps) { & "Step-$s" }
Write-Step 'Finished'
Write-Info "Log: $(Join-Path $script:Work 'speedups.log')"
