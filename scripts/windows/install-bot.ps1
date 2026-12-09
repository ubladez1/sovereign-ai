# Sovereign AI Bot Mode (optional add-on, docs/BOT.md) setup. Run as the normal user, not elevated:
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\install-bot.ps1
# Options: -BriefTime 06:30  -SkipTasks  -SkipVenv
# Creates folders under Documents\Sovereign AI, the secrets folder, a config template,
# a small Python env for the routines, copies the engine files, and registers three
# scheduled tasks. It never writes secret values and never touches the Desktop.

param(
    [string]$BriefTime = '06:30',
    [switch]$SkipTasks,
    [switch]$SkipVenv
)

$ErrorActionPreference = 'Stop'
$Repo = Resolve-Path (Join-Path $PSScriptRoot '..\..')
$Root = if ($env:SOVEREIGN_ROOT) { $env:SOVEREIGN_ROOT } else { Join-Path $env:USERPROFILE 'Documents\Sovereign AI' }
$Data = if ($env:DATA_DIR) { $env:DATA_DIR } elseif ($env:OPEN_WEBUI_DATA_DIR) { $env:OPEN_WEBUI_DATA_DIR } else { Join-Path $env:USERPROFILE 'open-webui-data' }
$Lib = Join-Path $Data 'lib'
$Secrets = Join-Path $env:USERPROFILE '.sovereign-ai\secrets'
$Venv = Join-Path $env:LOCALAPPDATA 'AIStack\sai-bot-venv'

# 1. Folders
$dirs = 'Inbox','Scratch','Notes','Summaries\Inbox','Jobs\inbox','Jobs\working','Jobs\done','Jobs\failed','config\state','_work\bot-logs'
foreach ($d in $dirs) { New-Item -ItemType Directory -Force -Path (Join-Path $Root $d) | Out-Null }
Write-Host "Sovereign AI Bot Mode folders ready under $Root"

# 2. Secrets folder, readable only by this user (values are added by hand; see docs/BOT.md)
New-Item -ItemType Directory -Force -Path $Secrets | Out-Null
& icacls $Secrets /inheritance:r /grant:r "$($env:USERNAME):(OI)(CI)F" | Out-Null
Write-Host "Secrets folder (this user only): $Secrets"

# 3. Config template (never overwrites an existing config)
$Cfg = Join-Path $Root 'config\sai_bot.json'
if (-not (Test-Path $Cfg)) {
    Copy-Item (Join-Path $Repo 'config\sai_bot.example.json') $Cfg
    Write-Host "Wrote config template: $Cfg"
} else {
    Write-Host "Kept existing config: $Cfg"
}

# 4. Engine files into the Open WebUI lib folder
& (Join-Path $PSScriptRoot 'install-lib.ps1')

# 5. Python for the routines (stdlib + pypdf for PDFs + tzdata for time zones)
if (-not $SkipVenv) {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'uv was not found on PATH (it is used for Open WebUI already).' }
    if (-not (Test-Path (Join-Path $Venv 'Scripts\python.exe'))) { & uv venv --python 3.11 $Venv }
    & uv pip install --python (Join-Path $Venv 'Scripts\python.exe') 'pypdf>=5,<7' 'tzdata'
}
$PyW = Join-Path $Venv 'Scripts\pythonw.exe'
$Bot = Join-Path $Lib 'sai_bot.py'

# 6. Scheduled tasks (current user, limited rights, hidden, one instance at a time)
if (-not $SkipTasks) {
    if (-not (Test-Path $PyW)) { throw "Missing $PyW. Run without -SkipVenv first." }
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 2)
    $principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
    $at = [datetime]::ParseExact($BriefTime, 'HH:mm', $null)
    $tasks = @(
        @{ Name = 'SovereignAI-MorningBrief'; Cmd = 'brief'; Switch = 'morning_brief'; Trigger = (New-ScheduledTaskTrigger -Daily -At $at) },
        @{ Name = 'SovereignAI-InboxWatch';   Cmd = 'inbox'; Switch = 'inbox_watch'; Trigger = (New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 5)) },
        @{ Name = 'SovereignAI-JobsWatch';    Cmd = 'jobs'; Switch = 'jobs_inbox';  Trigger = (New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 2)) }
    )
    foreach ($t in $tasks) {
        Unregister-ScheduledTask -TaskName $t.Name -Confirm:$false -ErrorAction SilentlyContinue
        $action = New-ScheduledTaskAction -Execute $PyW -Argument "`"$Bot`" $($t.Cmd)" -WorkingDirectory $Root
        Register-ScheduledTask -TaskName $t.Name -Action $action -Trigger $t.Trigger -Settings $settings `
            -Principal $principal -Description "Sovereign AI Bot Mode routine: $($t.Cmd). Does nothing until routines.$($t.Switch) is true in config\sai_bot.json (docs/BOT.md)" | Out-Null
        Write-Host "Registered $($t.Name)"
    }
}

Write-Host ''
Write-Host 'Next steps (docs/BOT.md):'
Write-Host "  1. Edit $Cfg. Every Bot Mode feature is off until you switch it on: routines.morning_brief, routines.inbox_watch, routines.jobs_inbox, mail, calendar, code_runner, mcp_servers.files and mcp_servers.home. Add a feature's secrets before turning it on."
Write-Host "  2. Put each secret in its own file in $Secrets (imap_password, calendar_ics_url, owui_api_key, home_assistant_token)."
Write-Host "  3. Check: & `"$($Venv)\Scripts\python.exe`" `"$Bot`" check"
Write-Host '  4. Restart Open WebUI so the Sovereign pipe loads the new files.'
