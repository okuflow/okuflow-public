#requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^\d+\.\d+\.\d+$')][string]$Version,
    [string]$OutputDirectory,
    [string]$KitRoot,
    [ValidateRange(1,64)][int]$Jobs = 2,
    [switch]$AllowUnsignedPreview
)
$ErrorActionPreference = 'Stop'
if (-not $IsWindows) { throw 'Run the Windows builder in a local x64 Windows VM.' }
if ($KitRoot) { . (Join-Path $PSScriptRoot 'windows-build/prepare_local_builder.ps1') -KitRoot $KitRoot -Jobs $Jobs }
. (Join-Path $PSScriptRoot 'windows-installer/common.ps1')
. (Join-Path $PSScriptRoot 'windows-installer/publication_time.ps1')
. (Join-Path $PSScriptRoot 'windows-installer/release_evidence.ps1')
$repository = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$parsedVersion = [version]$Version
if ($parsedVersion.Major -gt 255 -or $parsedVersion.Minor -gt 255 -or $parsedVersion.Build -gt 65535) { throw 'Version exceeds MSI field limits.' }
if (-not $AllowUnsignedPreview -and -not $env:OKUFLOW_SIGN_CERT_SHA1) { throw 'Supply a trusted signing identity or explicitly choose -AllowUnsignedPreview.' }
. (Join-Path $PSScriptRoot 'windows-build\work_dir.ps1')
# Release artifacts go to the checkout's ignored .release/<version> folder.
if (-not $OutputDirectory) { $OutputDirectory = Join-Path (Get-OkuFlowWorkLayout -RepoPath $repository).PrimaryCheckout ".release/$Version" }
$OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory)
if (Test-Path -LiteralPath $OutputDirectory) { throw 'Use a fresh output directory; existing release artifacts are never overwritten.' }
function Assert-CleanSource {
    $commit = & git -C $repository rev-parse HEAD
    if ($LASTEXITCODE -ne 0) { throw 'Cannot identify source commit.' }
    $status = @(& git -C $repository status --porcelain --untracked-files=normal)
    if ($LASTEXITCODE -ne 0 -or $status.Count) { throw 'Release automation requires a clean source checkout.' }
    if ($script:sourceCommit -and $commit -ne $script:sourceCommit) { throw 'Source commit changed during release.' }
    $commit
}
$script:sourceCommit = $null
$script:sourceCommit = Assert-CleanSource
$work = Get-OkuFlowLocalPath "release-runs/$Version-$([Guid]::NewGuid().ToString('N'))" -RepoPath $repository
New-Item -ItemType Directory -Path $work -Force | Out-Null
$started = [DateTime]::UtcNow
Push-Location $repository
try {
    $env:CMAKE_ARGS = '-DOKUFLOW_CONTROL_CATALOG_EDITION:STRING=v1 -DOKUFLOW_MCP_DEPLOYED_IMAGE_POLICY:BOOL=ON'
    if ($KitRoot) {
        $wixDir = Get-OkuFlowLocalPath 'installer-tools/wix-5.0.2' -RepoPath $repository
        New-Item -ItemType Directory -Force -Path $wixDir | Out-Null
        Copy-Item -LiteralPath "$env:OKUFLOW_LOCAL_SDK/wix.5.0.2.nupkg" -Destination $wixDir
    }
    & (Join-Path $PSScriptRoot 'build_release_bundle.bat') --package-only 2>&1 |
        Tee-Object -FilePath (Join-Path $work 'bundle.log')
    if ($LASTEXITCODE) { throw 'Shipping bundle build failed.' }
    [void](Assert-CleanSource)
    $bundle = @('OkuFlow', 'OkuFlow2') | ForEach-Object {
        $path = Join-Path $repository "dist/$_"
        $manifestPath = Join-Path $path 'release-manifest.json'
        if (Test-Path -LiteralPath $manifestPath) {
            $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
            if ($manifest.sourceCommit -eq $sourceCommit -and -not $manifest.sourceTreeDirty -and
                (Get-PublicationUtcTimestamp $manifest.generatedUtc) -ge $started) { $path }
        }
    } | Select-Object -Last 1
    if (-not $bundle) { throw 'No fresh, clean bundle matches this source commit.' }
    $build = if ($env:OKUFLOW_BUNDLE_BUILD_DIR) { $env:OKUFLOW_BUNDLE_BUILD_DIR }
             else { Join-Path (Get-OkuFlowWorkLayout -RepoPath $repository).WorkDir 'build/release-bundle' }
    & (Join-Path $PSScriptRoot 'check_release_targets.ps1') -BuildDirectory $build -Application (Join-Path $bundle 'app/OkuFlowApp.exe')
    $snapshot = New-VerifiedBundleSnapshot $bundle (Join-Path $work 'payload')
    & (Join-Path $PSScriptRoot 'windows-installer/pe_import_audit.ps1') -BundlePath $snapshot.path
    New-Item -ItemType Directory -Path $OutputDirectory | Out-Null
    & (Join-Path $PSScriptRoot 'build_msi.ps1') -Version $Version -BundlePath $snapshot.path -OutputDirectory $OutputDirectory -AllowUnsignedPreview:$AllowUnsignedPreview -SnapshotVerified
    $msi = Join-Path $OutputDirectory "OkuFlow-$Version-x64.msi"
    $zip = Join-Path $OutputDirectory "OkuFlow-$Version-windows-x64.zip"
    [IO.Compression.ZipFile]::CreateFromDirectory($snapshot.path, $zip)
    $archive = [IO.Compression.ZipFile]::OpenRead($zip)
    try {
        $entries = @($archive.Entries | Where-Object { $_.Name })
        if ($entries.Count -ne $snapshot.records.Count) { throw 'ZIP payload count differs from the verified bundle.' }
        foreach ($record in $snapshot.records) {
            $entry = $archive.GetEntry($record.path)
            if (-not $entry -or $entry.Length -ne $record.bytes) { throw "Missing/changed ZIP entry: $($record.path)" }
            $stream = $entry.Open()
            $sha = [Security.Cryptography.SHA256]::Create()
            try { $hash = [Convert]::ToHexString($sha.ComputeHash($stream)).ToLowerInvariant() }
            finally { $sha.Dispose(); $stream.Dispose() }
            if ($hash -ne $record.sha256) { throw "ZIP hash mismatch: $($record.path)" }
        }
    } finally { $archive.Dispose() }
    $assets = @($msi, $zip)
    $checksums = Join-Path $OutputDirectory 'SHA256SUMS.txt'
    $assets | ForEach-Object { '{0} *{1}' -f (Get-FileHash -LiteralPath $_).Hash.ToLowerInvariant(), (Split-Path $_ -Leaf) } |
        Set-Content -LiteralPath $checksums -Encoding utf8NoBOM
    [void](Assert-CleanSource)
    $targets = Get-Content (Join-Path $PSScriptRoot 'windows-installer/release_targets.json') -Raw | ConvertFrom-Json
    [ordered]@{
        schema = 'okuflow.windows-build.v1'
        version = $Version
        sourceCommit = $sourceCommit
        unsignedPreview = [bool]$AllowUnsignedPreview
        targets = $targets
        files = @(Get-OkuFlowAssetFacts ($assets + $checksums))
    } | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $OutputDirectory 'build.json') -Encoding utf8NoBOM
    Write-Output "Packages verified at $OutputDirectory. Runtime testing is separate."
} finally { Pop-Location }
