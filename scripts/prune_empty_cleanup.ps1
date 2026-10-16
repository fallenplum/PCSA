$ErrorActionPreference = 'Stop'
$cleanupRootPath = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$cleanupPlan = Get-Content -LiteralPath (Join-Path $cleanupRootPath 'report/cleanup/SEALED_CLEANUP_PLAN.json') -Raw | ConvertFrom-Json
$cleanupBasePath = [IO.Path]::GetFullPath($cleanupPlan.base)
$cleanupCandidateDirectories = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
foreach ($entry in $cleanupPlan.delete_files) {
    $candidateDirectory = [IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($entry.path))
    while ($candidateDirectory -and $candidateDirectory -ne $cleanupBasePath -and [IO.Path]::GetDirectoryName($candidateDirectory) -ne $cleanupBasePath) {
        if (-not $candidateDirectory.StartsWith($cleanupBasePath + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Wrong empty-directory target' }
        if ($candidateDirectory.Split('\') | Where-Object { $_ -in @('.git','.ssh','.codex','.agents','.aws') }) { throw 'Protected empty-directory target' }
        $null = $cleanupCandidateDirectories.Add($candidateDirectory)
        $candidateDirectory = [IO.Path]::GetDirectoryName($candidateDirectory)
    }
}
$removedDirectories = @()
foreach ($candidateDirectory in @($cleanupCandidateDirectories | Sort-Object Length -Descending)) {
    if (-not (Test-Path -LiteralPath $candidateDirectory -PathType Container)) { continue }
    $candidateEntry = Get-Item -LiteralPath $candidateDirectory -Force
    if ($candidateEntry.Attributes -band [IO.FileAttributes]::ReparsePoint) { continue }
    if (-not (Get-ChildItem -LiteralPath $candidateDirectory -Force | Select-Object -First 1)) {
        Remove-Item -LiteralPath $candidateDirectory -Force
        $removedDirectories += $candidateDirectory
    }
}
@{ status='COMPLETE'; removed_empty_directories=$removedDirectories; recursive_delete_used=$false } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $cleanupRootPath 'report/cleanup/EMPTY_DIRECTORY_CLEANUP.json') -Encoding utf8
Write-Output "Removed verified empty directories: $($removedDirectories.Count)"
