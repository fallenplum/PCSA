param([string]$PlanPath = 'report/cleanup/SEALED_CLEANUP_PLAN.json', [ValidateSet('All','Files','Worktrees')][string]$Stage = 'All')
$ErrorActionPreference = 'Stop'
$cleanupRootPath = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$cleanupPlanAbsolutePath = [IO.Path]::GetFullPath((Join-Path $cleanupRootPath $PlanPath))
$cleanupPlan = Get-Content -LiteralPath $cleanupPlanAbsolutePath -Raw | ConvertFrom-Json
$cleanupBasePath = [IO.Path]::GetFullPath($cleanupPlan.base)
if (-not $cleanupPlan.sealed -or $cleanupRootPath -ne [IO.Path]::GetFullPath($cleanupPlan.active_checkout)) { throw 'Unsealed or wrong workspace plan' }
if ($Stage -ne 'Files') {
    $cleanupArchive = Get-Content -LiteralPath (Join-Path $cleanupRootPath 'report/cleanup/REMOTE_ARCHIVE_RECEIPT.json') -Raw | ConvertFrom-Json
    if ($cleanupArchive.status -ne 'ARCHIVED_AND_REMOTE_VERIFIED') { throw 'Remote archival not complete' }
}
$cleanupLogPath = Join-Path $cleanupRootPath 'report/cleanup/LOCAL_EXECUTION.jsonl'

function Assert-CleanupTarget([string]$CandidatePath) {
    $resolvedCandidate = [IO.Path]::GetFullPath($CandidatePath)
    $expectedPrefix = $cleanupBasePath.TrimEnd('\') + '\'
    if (-not $resolvedCandidate.StartsWith($expectedPrefix, [StringComparison]::OrdinalIgnoreCase)) { throw "Out of workspace: $resolvedCandidate" }
    $relativeCandidate = $resolvedCandidate.Substring($expectedPrefix.Length)
    if ($relativeCandidate.Split('\') | Where-Object { $_ -in @('.git','.ssh','.aws','.codex','.agents') }) { throw "Protected target: $resolvedCandidate" }
    $parentCandidate = $resolvedCandidate
    while ($parentCandidate -and $parentCandidate -ne $cleanupBasePath) {
        if (Test-Path -LiteralPath $parentCandidate) {
            $entryCandidate = Get-Item -LiteralPath $parentCandidate -Force
            if ($entryCandidate.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Reparse path refused: $parentCandidate" }
        }
        $parentCandidate = [IO.Path]::GetDirectoryName($parentCandidate)
    }
    return $resolvedCandidate
}

function Add-CleanupReceipt($Receipt) {
    $Receipt | ConvertTo-Json -Compress -Depth 6 | Add-Content -LiteralPath $cleanupLogPath -Encoding utf8
}

# Move unique nontracked valid results and checkpoints first. Move stays on the same drive.
foreach ($entry in @($cleanupPlan.preserve_moves | Where-Object { $Stage -ne 'Worktrees' })) {
    $sourcePath = Assert-CleanupTarget $entry.source
    $destinationPath = Assert-CleanupTarget $entry.destination
    if (Test-Path -LiteralPath $destinationPath) {
        if ((Get-FileHash -LiteralPath $destinationPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.sha256) { throw 'Archive mismatch' }
        if (-not (Test-Path -LiteralPath $sourcePath)) { continue }
        throw "Both source and archive exist: $sourcePath"
    }
    if ((Get-FileHash -LiteralPath $sourcePath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.sha256) { throw "Changed source: $sourcePath" }
    $null = New-Item -ItemType Directory -Path ([IO.Path]::GetDirectoryName($destinationPath)) -Force
    Move-Item -LiteralPath $sourcePath -Destination $destinationPath
    Add-CleanupReceipt @{ action='preserved_move'; source=$sourcePath; destination=$destinationPath; bytes=$entry.bytes; sha256=$entry.sha256 }
}

$deletedBytes = 0L
$deletedCount = 0
foreach ($entry in @($cleanupPlan.delete_files | Where-Object { $Stage -ne 'Worktrees' })) {
    $targetPath = Assert-CleanupTarget $entry.path
    if (-not (Test-Path -LiteralPath $targetPath)) { continue }
    $actualFile = Get-Item -LiteralPath $targetPath -Force
    if ($actualFile.Length -ne $entry.bytes -or (Get-FileHash -LiteralPath $targetPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.sha256) { throw "Changed deletion candidate: $targetPath" }
    Remove-Item -LiteralPath $targetPath -Force
    Add-CleanupReceipt @{ action='deleted_file'; path=$targetPath; bytes=$entry.bytes; sha256=$entry.sha256; reason=$entry.reason }
    $deletedBytes += $entry.bytes
    $deletedCount += 1
    if ($deletedCount % 1000 -eq 0) { Write-Output "Deleted verified files: $deletedCount" }
}

# Git removes duplicate tracked worktrees only after all unique local files were handled.
foreach ($entry in @($cleanupPlan.worktrees_to_remove | Where-Object { $Stage -ne 'Files' })) {
    $targetPath = Assert-CleanupTarget $entry.path
    if (-not (Test-Path -LiteralPath $targetPath)) { continue }
    $headBefore = (& git -C $targetPath rev-parse HEAD).Trim()
    if ($headBefore -ne $entry.head) { throw "Worktree moved: $targetPath" }
    $archiveCommit = (& git -C $cleanupRootPath rev-parse ('refs/tags/' + $entry.archive_tag)).Trim()
    if ($archiveCommit -ne $entry.head) { throw "No exact archived commit for $targetPath" }
    $remainingFiles = & git -C $targetPath ls-files --others --exclude-standard
    $remainingIgnored = & git -C $targetPath ls-files --others --ignored --exclude-standard
    if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect remaining ignored files' }
    foreach ($relativePath in @($remainingFiles) + @($remainingIgnored)) {
        if (-not $relativePath) { continue }
        $localPath = Join-Path $targetPath $relativePath
        if (Test-Path -LiteralPath $localPath -PathType Leaf) {
            try { $null = Assert-CleanupTarget $localPath } catch { continue }
            throw "Unplanned unique file remains in retired worktree: $localPath"
        }
    }
    # Remove only junction entries identified during read-only inventory, never their targets.
    $inventory = Get-Content -LiteralPath (Join-Path $cleanupRootPath 'report/cleanup/LOCAL_INVENTORY.json') -Raw | ConvertFrom-Json
    $treeInventory = $inventory.results | Where-Object { $_.root -eq $targetPath }
    foreach ($link in @($treeInventory.links)) {
        if (-not $link) { continue }
        $linkPath = [IO.Path]::GetFullPath($link.path)
        if (-not $linkPath.StartsWith($targetPath + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Wrong worktree link' }
        $null = Assert-CleanupTarget ([IO.Path]::GetDirectoryName($linkPath))
        $linkEntry = Get-Item -LiteralPath $linkPath -Force -ErrorAction SilentlyContinue
        if ($linkEntry) {
            if (-not ($linkEntry.Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw 'Link changed to a real directory' }
            Remove-Item -LiteralPath $linkPath -Force
            Add-CleanupReceipt @{ action='removed_junction_entry_only'; path=$linkPath; original_target=$link.target }
        }
    }
    # No recursive shell deletion: Git's worktree operation is scoped to the verified exact root.
    & git -C $cleanupRootPath worktree remove --force $targetPath
    if ($LASTEXITCODE -ne 0) { throw "Git worktree removal failed: $targetPath" }
    Add-CleanupReceipt @{ action='removed_duplicate_worktree'; path=$targetPath; archived_commit=$entry.head; archive_tag=$entry.archive_tag }
    Write-Output "Removed duplicate worktree: $($entry.name)"
}
Add-CleanupReceipt @{ action='local_cleanup_stage_complete'; stage=$Stage; deleted_files=$deletedCount; explicit_deleted_bytes=$deletedBytes; preserved_moves=@($cleanupPlan.preserve_moves).Count }
Write-Output "Cleanup complete. Deleted $deletedCount files plus archived duplicate worktrees."
