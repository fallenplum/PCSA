param([int]$IntervalSeconds=1800)
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
$log = Join-Path $repo "logs\cptransformer_pcsa_halfhour_monitor.log"
$statusPath = Join-Path $repo "results\CPTRANSFORMER_PCSA_COMPARISON_STATUS.json"
$trainLog = Join-Path $repo "outputs\crosschem\Zn-ion\CPTransformer-FM\seed42\train.log"
while ($true) {
  $stamp = Get-Date -Format o
  $status = if (Test-Path $statusPath) { Get-Content $statusPath -Raw } else { "missing_status" }
  $gpu = (& nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>&1) -join " "
  $tail = if (Test-Path $trainLog) { (Get-Content $trainLog -Tail 8) -join " | " } else { "missing_train_log" }
  Add-Content $log "[$stamp] gpu=$gpu status=$status tail=$tail"
  if ($status -match '"status"\s*:\s*"(COMPLETE|FAILED)"') { break }
  Start-Sleep -Seconds $IntervalSeconds
}
