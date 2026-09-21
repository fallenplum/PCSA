$ErrorActionPreference = "Stop"

$repo = Split-Path -Parent $PSScriptRoot
$python = "D:\Anaconda\envs\tslib\python.exe"
$logs = Join-Path $repo "logs"
$runtime = Join-Path $repo "results\scheduled_seed42_runtime.json"
$orchestratorStdout = Join-Path $logs "cptransformer_pcsa_seed42_scheduled_stdout.log"
$orchestratorStderr = Join-Path $logs "cptransformer_pcsa_comparison_stderr.log"
$monitorStdout = Join-Path $logs "experiment_chain_monitor_scheduled_stdout.log"
$monitorStderr = Join-Path $logs "experiment_chain_monitor_scheduled_stderr.log"

New-Item -ItemType Directory -Path $logs -Force | Out-Null
Set-Location -LiteralPath $repo

$monitor = Start-Process `
    -FilePath $python `
    -ArgumentList @("scripts\monitor_experiment_chain.py", "--interval-seconds", "1800") `
    -WorkingDirectory $repo `
    -WindowStyle Hidden `
    -RedirectStandardOutput $monitorStdout `
    -RedirectStandardError $monitorStderr `
    -PassThru

$payload = [ordered]@{
    status = "running"
    started_at = [DateTimeOffset]::UtcNow.ToString("o")
    task_pid = $PID
    monitor_pid = $monitor.Id
    orchestrator_pid = $null
    command = "$python scripts/run_cptransformer_pcsa_comparison.py --resume --gpu 0 --seeds 42"
}
$payload | ConvertTo-Json | Set-Content -LiteralPath $runtime -Encoding utf8

try {
    $orchestrator = Start-Process `
        -FilePath $python `
        -ArgumentList @("scripts\run_cptransformer_pcsa_comparison.py", "--resume", "--gpu", "0", "--seeds", "42") `
        -WorkingDirectory $repo `
        -WindowStyle Hidden `
        -RedirectStandardOutput $orchestratorStdout `
        -RedirectStandardError $orchestratorStderr `
        -PassThru
    $payload.orchestrator_pid = $orchestrator.Id
    $payload | ConvertTo-Json | Set-Content -LiteralPath $runtime -Encoding utf8
    $orchestrator.WaitForExit()
    $payload.status = if ($orchestrator.ExitCode -eq 0) { "complete" } else { "failed" }
    $payload.exit_code = $orchestrator.ExitCode
}
catch {
    $payload.status = "failed"
    $payload.error = $_.Exception.ToString()
    throw
}
finally {
    $payload.finished_at = [DateTimeOffset]::UtcNow.ToString("o")
    $payload | ConvertTo-Json | Set-Content -LiteralPath $runtime -Encoding utf8
    if ($monitor -and -not $monitor.HasExited) {
        Stop-Process -Id $monitor.Id -ErrorAction SilentlyContinue
    }
}
