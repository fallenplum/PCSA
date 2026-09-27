$ErrorActionPreference = 'Continue'
$repo = 'D:\develop\patchtst\battery_ai\battery-tsfm-bdtf-paper'
$python = 'D:\Anaconda\envs\tslib\python.exe'
$pcsaRunStatus = 'D:\develop\patchtst\battery_ai\battery-tsfm-forensic-r1\results\pcsa_f4_matched_state_control_r1\RUN_STATUS.json'
$log = Join-Path $repo 'logs\local_baseline_recovery_after_pcsa_20260927.log'

New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
Set-Content -Path $log -Value ("CHAIN_START " + (Get-Date).ToUniversalTime().ToString('o'))

function Test-PcsaF4Complete {
    if (-not (Test-Path -LiteralPath $pcsaRunStatus)) { return $false }
    try {
        $s = Get-Content -LiteralPath $pcsaRunStatus -Raw | ConvertFrom-Json
        return ($s.status -eq 'COMPLETE' -and [int]$s.completed -eq [int]$s.total -and [int]$s.total -eq 16 -and @($s.failed).Count -eq 0)
    } catch {
        return $false
    }
}

while (-not (Test-PcsaF4Complete)) {
    Add-Content -Path $log -Value ("WAIT_PCSA_F4_COMPLETE " + (Get-Date).ToUniversalTime().ToString('o'))
    Start-Sleep -Seconds 30
}

Push-Location $repo
Add-Content -Path $log -Value ("START_LOCAL_BASELINE_LI_LODO " + (Get-Date).ToUniversalTime().ToString('o'))
& $python -u scripts/run_selected_baselines_local.py --resume --stage li_lodo --gpus 0 --no-parallel 2>&1 | Tee-Object -FilePath $log -Append
Add-Content -Path $log -Value ("END_LOCAL_BASELINE_LI_LODO exit=$LASTEXITCODE " + (Get-Date).ToUniversalTime().ToString('o'))
Pop-Location
