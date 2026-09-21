param(
    [Parameter(Mandatory = $true)][int]$ParentPid,
    [Parameter(Mandatory = $true)][int]$GpuChildPid,
    [Parameter(Mandatory = $true)][string]$DonePath,
    [Parameter(Mandatory = $true)][string]$Repository,
    [Parameter(Mandatory = $true)][string]$PythonPath
)

$ErrorActionPreference = "Stop"
$transitionLog = Join-Path $Repository "logs/selected_baselines_scheduler_transition.log"
$stdoutLog = Join-Path $Repository "logs/selected_baselines_queued_stdout.log"
$stderrLog = Join-Path $Repository "logs/selected_baselines_queued_stderr.log"

New-Item -ItemType Directory -Path (Split-Path -Parent $transitionLog) -Force | Out-Null
"$(Get-Date -Format o) watcher started parent=$ParentPid gpu_child=$GpuChildPid" |
    Add-Content -LiteralPath $transitionLog -Encoding UTF8

while (Get-Process -Id $GpuChildPid -ErrorAction SilentlyContinue) {
    Start-Sleep -Seconds 10
}

$done = $false
for ($attempt = 0; $attempt -lt 60; $attempt++) {
    if (Test-Path -LiteralPath $DonePath -PathType Leaf) {
        $done = $true
        break
    }
    Start-Sleep -Seconds 10
}

if (-not $done) {
    Add-Type -TypeDefinition 'using System; using System.Runtime.InteropServices; public static class NtResumeHelper { [DllImport("ntdll.dll")] public static extern int NtResumeProcess(IntPtr handle); }'
    $parent = Get-Process -Id $ParentPid -ErrorAction SilentlyContinue
    if ($parent) {
        $resumeCode = [NtResumeHelper]::NtResumeProcess($parent.Handle)
        "$(Get-Date -Format o) DONE missing; resumed old parent code=$resumeCode" |
            Add-Content -LiteralPath $transitionLog -Encoding UTF8
    }
    exit 2
}

Start-Sleep -Seconds 15
$parent = Get-Process -Id $ParentPid -ErrorAction SilentlyContinue
if ($parent) {
    Stop-Process -Id $ParentPid -Force
}

$arguments = @(
    "scripts/run_selected_baselines_local.py",
    "--resume",
    "--gpus",
    "0"
)
$newProcess = Start-Process -FilePath $PythonPath `
    -ArgumentList $arguments `
    -WorkingDirectory $Repository `
    -WindowStyle Hidden `
    -RedirectStandardOutput $stdoutLog `
    -RedirectStandardError $stderrLog `
    -PassThru

$pidPath = Join-Path $Repository "results/SELECTED_BASELINES_RESTART_PID.txt"
$newProcess.Id | Set-Content -LiteralPath $pidPath -Encoding ASCII
"$(Get-Date -Format o) started queued scheduler pid=$($newProcess.Id)" |
    Add-Content -LiteralPath $transitionLog -Encoding UTF8

