# Registers the live signals bot as a Windows scheduled task: every 3 minutes, 20 seconds after each 3-minute candle
# closes (OANDA candles start on :00, :03, :06 ...). Run once in PowerShell from C:\signals-bot:
#   powershell -ExecutionPolicy Bypass -File tools\setup_task.ps1
# Remove it: Unregister-ScheduledTask -TaskName "Signals bot live" -Confirm:$false
$root = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $root ".venv\Scripts\python.exe"
$python = if (Test-Path $venv) { $venv } else { (Get-Command python).Source }
$now = Get-Date
$start = $now.Date.AddHours($now.Hour).AddMinutes([math]::Ceiling(($now.Minute + 1) / 3) * 3).AddSeconds(20)
$trigger = New-ScheduledTaskTrigger -Once -At $start -RepetitionInterval (New-TimeSpan -Minutes 3)
$action = New-ScheduledTaskAction -Execute $python -Argument "-m signals.live" -WorkingDirectory $root
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 3) -DontStopIfGoingOnBatteries -AllowStartIfOnBatteries
Register-ScheduledTask -TaskName "Signals bot live" -Trigger $trigger -Action $action -Settings $settings -Force | Out-Null
Write-Host "Registered 'Signals bot live': every 3 minutes from $start ($python -m signals.live)"
