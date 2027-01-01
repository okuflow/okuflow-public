#requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^\d+\.\d+\.\d+$')][string]$Version,
    [Parameter(Mandatory)][string]$NotesFile,
    [Parameter(Mandatory)][string]$PackageDirectory,
    [string[]]$TestReceipt = @(),
    # The public repository holds a filtered copy of this source with its own
    # commits. Name the public commit that matches the commit being built.
    [ValidatePattern('^[0-9a-f]{40}$')][string]$PublicSourceCommit,
    [switch]$PrepareDraft,
    [switch]$Publish
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'windows-installer/release_evidence.ps1')
. (Join-Path $PSScriptRoot 'windows-installer/github_draft.ps1')
if ($PrepareDraft -and $Publish) { throw 'Choose either -PrepareDraft or -Publish.' }
$upload = $PrepareDraft -or $Publish
$repository = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$notes = (Resolve-Path -LiteralPath $NotesFile).Path
$tag = "v$Version"
$parsedVersion = [version]$Version
if ($parsedVersion.Major -gt 255 -or $parsedVersion.Minor -gt 255 -or $parsedVersion.Build -gt 65535) { throw 'Version exceeds MSI field limits.' }
if ($upload -and -not $PublicSourceCommit) { throw 'Publication requires -PublicSourceCommit, the public commit that matches this source.' }
$publicRepository = $script:OkuFlowGitHubRepository
$publicUrl = "https://github.com/$publicRepository.git"
# Paths the public copy may leave out or word differently: notes, plans,
# private test fixtures, the opt-in benchmarks and documentation that
# neither the release build nor the bundle reads. Everything else, including
# the README, COMMERCIAL.md, LICENSE and THIRD_PARTY_LICENSES.md copied into
# the bundle, must be identical.
$publicCopyMayDiffer = @(
    '^(Notes|improvement_ideas|android|tests/data|tools/bench)/',
    '^docs/(?!(THIRD_PARTY_LICENSES\.md|portable_start_here\.txt)$)',
    '^(agents|CLAUDE|TODO|CHANGELOG)\.md$',
    '^tests/(README\.md|test_impact\.json)$',
    '^src/[^/]+/README\.md$',
    '^scripts/uct/formula-pack-NOTICE\.txt$'
)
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

# Local validation and note preparation use only Git and PowerShell 7.
# The private manifest is a trusted builder output, never a public asset.
$directory = (Resolve-Path -LiteralPath $PackageDirectory).Path
$build = Get-Content -LiteralPath (Join-Path $directory 'build.json') -Raw | ConvertFrom-Json
$targets = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'windows-installer/release_targets.json') -Raw | ConvertFrom-Json
if ($build.schema -cne 'okuflow.windows-build.v1' -or $build.sourceCommit -cne $sourceCommit -or
    $build.version -cne $Version -or $build.unsignedPreview -isnot [bool] -or
    $build.targets.platform -cne $targets.platform -or
    ($build.targets.cuda -join ',') -cne ($targets.cuda -join ',') -or
    ($build.targets.hip -join ',') -cne ($targets.hip -join ',')) {
    throw 'Package source, version or hardware coverage differs from the requested release.'
}
$assets = @((Join-Path $directory "OkuFlow-$Version-x64.msi"), (Join-Path $directory "OkuFlow-$Version-windows-x64.zip"))
$checksums = Join-Path $directory 'SHA256SUMS.txt'
$coverage = @(Get-OkuFlowTestSummary -SourceCommit $sourceCommit -Files $assets -Receipts $TestReceipt)
$verified = $coverage + @(Get-OkuFlowAssetFacts @($checksums))
if (@($build.files).Count -ne 3) { throw 'Expected three release assets.' }
foreach ($file in $verified) {
    $record = @($build.files | Where-Object name -CEQ $file.name)
    if ($record.Count -ne 1 -or $file.sha256 -cne $record[0].sha256 -or $file.bytes -ne $record[0].bytes) {
        throw "Asset differs from the trusted build manifest: $($file.name)"
    }
}
$expected = @($coverage | ForEach-Object { "$($_.sha256) *$($_.name)" })
if ((@(Get-Content -LiteralPath $checksums) -join "`n") -cne ($expected -join "`n")) { throw 'Incorrect checksum list.' }
$work = Join-Path $directory ('verification-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work | Out-Null
$coverage | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $work 'coverage.json') -Encoding utf8NoBOM
if (@($coverage | Where-Object state -eq 'Failed').Count) { throw "A matching asset test failed. See $work/coverage.json" }
if (!$upload -and $PublicSourceCommit) { throw 'Supply the public commit only for a draft or publication.' }
if ($PublicSourceCommit) {
    & git -C $repository fetch --quiet --no-tags $publicUrl $PublicSourceCommit
    if ($LASTEXITCODE -ne 0) { throw "Commit $PublicSourceCommit is not on $publicRepository." }
    $differing = @(& git -C $repository diff --no-renames --name-only $script:sourceCommit $PublicSourceCommit)
    if ($LASTEXITCODE -ne 0) { throw 'Cannot compare the public commit with this source.' }
    $buildInputs = @($differing | Where-Object { $path = $_; -not ($publicCopyMayDiffer | Where-Object { $path -match $_ }) })
    if ($buildInputs.Count) { throw "Public commit $PublicSourceCommit differs in build or bundle inputs: $($buildInputs -join ', ')" }
    $publicTag = @(& git -C $repository ls-remote --tags $publicUrl "refs/tags/$tag")
    if ($LASTEXITCODE -ne 0) { throw 'Cannot check public version immutability.' }
    if ($publicTag.Count) { throw "Public $tag already exists; choose a new version." }
    Write-Output "Public commit $PublicSourceCommit matches this source in every build and bundle input ($($differing.Count) documentation or private-only paths differ)."
}
if ($upload) {
    & gh auth status
    if ($LASTEXITCODE -ne 0) { throw 'GitHub CLI authentication is required.' }
}
Push-Location $repository
try {
    $title = "OkuFlow $Version"
    $publishedNotes = Join-Path $work 'release-notes.md'
    $trust = if ($build.unsignedPreview) { $title += ' (unsigned preview)'; 'Unsigned preview: when the installer starts, Windows SmartScreen may say "Windows protected your PC". Select **More info**, then **Run anyway**. Updates from inside OkuFlow can show the same prompt.' }
        else { 'Application executables and MSI use the configured trusted signing identity.' }
    $publishedSource = if ($upload) { $PublicSourceCommit } else { 'local verification only' }
    $testSummary = foreach ($file in $coverage) {
        $details = @($file.checks | ForEach-Object { "$($_.name) ($($_.result))" })
        if (!$details.Count) { $details = @('No matching test record') }
        "- **$($file.name)** — $($file.state). $($details -join ', ')"
    }
    @((Get-Content -LiteralPath $notes -Raw), '', $trust, '', "Source: $publishedSource", '',
      'The build verified the MSI payload, ZIP entries and embedded code for all Windows x64 GPU targets.',
      'Only the runtime checks listed below have been reported for these exact downloads.', '',
      ($testSummary -join "`n")) -join "`n" | Set-Content -LiteralPath $publishedNotes -Encoding utf8NoBOM
    [void](Assert-CleanSource)
    $receipt = [ordered]@{version=$Version;sourceCommit=$sourceCommit;publicSourceCommit=$PublicSourceCommit;published=$false}
    if ($upload) {
        & gh release create $tag @assets $checksums --repo $publicRepository --target $PublicSourceCommit --draft --title $title --notes-file $publishedNotes
        if ($LASTEXITCODE -ne 0) { throw 'Draft creation/upload failed; do not replace any existing assets.' }
        $draft = Read-OkuFlowGitHubDraft $Version
        $approval = Get-OkuFlowDraftApproval $Version $draft
        $localNotes = [IO.File]::ReadAllText($publishedNotes).Replace("`r`n", "`n").TrimEnd()
        if ($draft.targetCommitish -cne $PublicSourceCommit -or $draft.name -cne $title -or
            $draft.body.Replace("`r`n", "`n").TrimEnd() -cne $localNotes) {
            throw 'Uploaded source or notes differ. The release remains a draft.'
        }
        $download = Join-Path $work 'download-verification'
        & gh release download $tag --repo $publicRepository --dir $download --pattern '*.msi' --pattern '*.zip' --pattern SHA256SUMS.txt
        if ($LASTEXITCODE -ne 0) { throw 'Draft assets could not be verified; release remains a draft.' }
        foreach ($asset in @($assets) + @($checksums)) {
            $name = Split-Path $asset -Leaf
            $item = $draft.assets | Where-Object name -CEQ $name
            $original = $verified | Where-Object name -CEQ $name
            $digest = $original.sha256
            if ($item.digest -cne "sha256:$digest" -or $item.size -ne $original.bytes -or
                $digest -ne (Get-FileHash -LiteralPath (Join-Path $download $name)).Hash) {
                throw 'Uploaded asset hash differs. The release remains a draft.'
            }
        }
        [void](Assert-CleanSource)
        $receipt.draftApprovalSha256 = $approval
        if ($Publish) {
            Confirm-OkuFlowGitHubDraft $Version $approval
            $receipt.published = $true
        } else {
            Write-Output "Verified GitHub draft. Publish it from any computer with the following command."
            Write-Output "pwsh -NoProfile -File scripts/publish_github_draft.ps1 -Version $Version -ApprovalSha256 $approval"
        }
    }
    $receipt | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $work 'publication.json') -Encoding utf8NoBOM
    Write-Output "Verified release packages. Published=$($receipt.published). Records in $work"
} finally { Pop-Location }
