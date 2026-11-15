# Register logon tasks for the current user. Does not embed a username or SID.
# Run in an elevated or same-user PowerShell after the start scripts are in place:
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\register-scheduled-tasks.ps1

$ErrorActionPreference = 'Stop'
$Aistack = Join-Path $env:LOCALAPPDATA 'AIStack'

if (-not (Test-Path $Aistack)) {
    New-Item -ItemType Directory -Force -Path $Aistack | Out-Null
}

$tasks = @(
    @{ Name = 'AIStack-DoclingServe'; Script = 'start-docling-serve-hidden.vbs'; Delay = 'PT15S' },
    @{ Name = 'AIStack-OpenWebUI';    Script = 'start-open-webui-hidden.vbs';    Delay = 'PT25S' },
    @{ Name = 'AIStack-ComfyUI';      Script = 'start-comfyui-hidden.vbs';       Delay = 'PT40S' }
)

foreach ($t in $tasks) {
    $vbs = Join-Path $Aistack $t.Script
    if (-not (Test-Path $vbs)) {
        Write-Warning "Skipping $($t.Name): $vbs not found. Copy the matching start-*.cmd and .vbs files into $Aistack first."
        continue
    }
    Unregister-ScheduledTask -TaskName $t.Name -Confirm:$false -ErrorAction SilentlyContinue
    $action = New-ScheduledTaskAction -Execute 'wscript.exe' -Argument "`"$vbs`"" -WorkingDirectory $Aistack
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
    $trigger.Delay = $t.Delay
    $settings = New-ScheduledTaskSettingsSet `
        -AllowStartIfOnBatteries `
        -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit ([TimeSpan]::Zero) `
        -StartWhenAvailable `
        -MultipleInstances IgnoreNew
    $principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask `
        -TaskName $t.Name `
        -Action $action `
        -Trigger $trigger `
        -Settings $settings `
        -Principal $principal `
        -Description ("Start {0} at logon (AI stack)" -f $t.Name) | Out-Null
    Write-Host "Registered $($t.Name) (delay $($t.Delay))"
}

Write-Host "Done. Tasks run as $env:USERNAME at logon."
