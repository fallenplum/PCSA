$ErrorActionPreference = 'Stop'
$taskRoot = [IO.Path]::GetFullPath((Split-Path $PSScriptRoot -Parent))
$cleanupOut = Join-Path $taskRoot 'report/cleanup'
$plan = Get-Content -LiteralPath (Join-Path $cleanupOut 'BLOCKED_CACHE_PLAN.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$target = [IO.Path]::GetFullPath((Join-Path (Split-Path $taskRoot -Parent) 'pcsa_metric_fix_push_worktree'))
if ([IO.Path]::GetFullPath($plan.verified_target_root) -ne $target) { throw 'Target root mismatch' }
$blockedCache = Join-Path $target '.pytest_cache'
foreach ($directory in $plan.directories) {
    $absolute = [IO.Path]::GetFullPath($directory)
    if ($absolute -eq $blockedCache) { continue }
    if ($absolute -ne $target -and -not $absolute.StartsWith($target + '\', [StringComparison]::OrdinalIgnoreCase)) { throw "Outside target: $absolute" }
    if (Test-Path -LiteralPath $absolute) {
        if ((Get-Item -LiteralPath $absolute -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Unexpected link: $absolute" }
    }
}
$log = [IO.StreamWriter]::new((Join-Path $cleanupOut 'BLOCKED_COPY_EXECUTION.jsonl'), $false, [Text.UTF8Encoding]::new($false))
$removedCount = 0
$removedBytes = [long]0
try {
    foreach ($entry in $plan.files) {
        $absolute = [IO.Path]::GetFullPath($entry.path)
        if (-not $absolute.StartsWith($target + '\', [StringComparison]::OrdinalIgnoreCase) -or $absolute.StartsWith($blockedCache + '\', [StringComparison]::OrdinalIgnoreCase)) { throw "Unsafe path: $absolute" }
        $item = Get-Item -LiteralPath $absolute -Force
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Unexpected link: $absolute" }
        if ($item.Length -ne $entry.bytes -or (Get-FileHash -LiteralPath $absolute -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.sha256) { throw "Changed file: $absolute" }
        Remove-Item -LiteralPath $absolute -Force
        $log.WriteLine((@{action='deleted_verified_duplicate';path=$absolute;bytes=$entry.bytes;sha256=$entry.sha256} | ConvertTo-Json -Compress))
        $removedCount++
        $removedBytes += $entry.bytes
    }
} finally { $log.Dispose() }
foreach ($directory in ($plan.directories | Sort-Object Length -Descending)) {
    $absolute = [IO.Path]::GetFullPath($directory)
    if ($absolute -eq $target -or $absolute -eq $blockedCache -or -not (Test-Path -LiteralPath $absolute)) { continue }
    if ([IO.Directory]::EnumerateFileSystemEntries($absolute).GetEnumerator().MoveNext()) { throw "Unexpected remaining contents: $absolute" }
    Remove-Item -LiteralPath $absolute -Force
}
$children = @(Get-ChildItem -LiteralPath $target -Force)
if ($children.Count -ne 1 -or $children[0].FullName -ne $blockedCache) { throw 'Unexpected remainder' }
$receipt = @{status='ONLY_WINDOWS_ACL_CACHE_REMAINS';root=$target;blocked_path=$blockedCache;accessible_duplicate_files_removed=$removedCount;accessible_duplicate_bytes_removed=$removedBytes;root_children=@($children.Name);permission_repair_attempts=@('Get-Acl: Access denied','icacls /reset /T /C: Access denied','takeown /F: Access denied');manual_admin_required=$true}
$receipt | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $cleanupOut 'BLOCKED_CACHE_REMAINDER.json') -Encoding UTF8
$receipt | ConvertTo-Json -Depth 5
