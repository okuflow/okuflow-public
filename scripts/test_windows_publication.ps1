#Requires -Version 7.0
# No network or GPU. Simulate both sides of the GitHub release transfer.
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot 'windows-installer/release_evidence.ps1')
$dir = Join-Path ([IO.Path]::GetTempPath()) ('okuflow-publish-' + [guid]::NewGuid().ToString('N'))
$null = New-Item -ItemType Directory $dir
$private = 'a' * 40
$public = 'b' * 40
$version = '1.2.3'
$msi = Join-Path $dir "OkuFlow-$version-x64.msi"
$zip = Join-Path $dir "OkuFlow-$version-windows-x64.zip"
$sums = Join-Path $dir 'SHA256SUMS.txt'
$notes = Join-Path $dir 'notes.md'
$publisher = Join-Path $PSScriptRoot 'publish_windows_release.ps1'
$options = @{Version=$version;PackageDirectory=$dir;NotesFile=$notes}
$state = @{uploads=0; published=0; corrupt=$false; diff=''; draft=$null}
function git {
    $global:LASTEXITCODE = 0
    switch -Regex ($args -join ' ') {
        ' rev-parse HEAD$' { $private }
        ' status --porcelain | fetch --quiet |ls-remote --tags ' {}
        ' diff --no-renames ' { if ($state.diff) { $state.diff } }
        default { throw "Unexpected git request $args" }
    }
}
function gh {
    $global:LASTEXITCODE = 0
    switch -Regex ($args -join ' ') {
        '^auth status$' {}
        '^release create ' {
            if (($args[3..5] -join '|') -cne (@($msi,$zip,$sums) -join '|') -or '--draft' -notin $args) {
                throw 'Unexpected public file list or draft mode.'
            }
            $state.uploads++
            $files = foreach ($item in Get-OkuFlowAssetFacts @($msi,$zip,$sums)) {
                @{name=$item.name;id=$item.name;state='uploaded';size=$item.bytes;digest="sha256:$($item.sha256)"}
            }
            $state.draft = @{ databaseId=123;isDraft=$true;isPrerelease=$false;assets=$files;tagName=$args[2]
                targetCommitish=$args[$args.IndexOf('--target')+1];name=$args[$args.IndexOf('--title')+1]
                body=[IO.File]::ReadAllText($args[$args.IndexOf('--notes-file')+1]) }
        }
        '^release view ' { $state.draft | ConvertTo-Json -Depth 5 }
        '^release download ' {
            $out = $args[$args.IndexOf('--dir')+1]
            $null = New-Item -ItemType Directory $out
            Copy-Item -LiteralPath @($msi,$zip,$sums) -Destination $out
            if ($state.corrupt) { Add-Content (Join-Path $out 'SHA256SUMS.txt') 'changed' }
        }
        '^api --method PATCH repos/okuflow/okuflow-public/releases/123 ' {
            $state.published++
            "https://github.com/okuflow/okuflow-public/releases/tag/v$version"
        }
        default { throw "Unexpected gh request $args" }
    }
}
function Refuses([string]$Pattern) {
    try { & $publisher @options -PublicSourceCommit $public -Publish | Out-Null }
    catch { if ($_.Exception.Message -notmatch $Pattern) { throw }; return }
    throw "Expected refusal matching $Pattern"
}
try {
    Set-Content $notes 'New camera controls'
    Set-Content $msi 'installer'
    Set-Content $zip 'archive'
    Get-OkuFlowAssetFacts @($msi,$zip) | ForEach-Object { "$($_.sha256) *$($_.name)" } | Set-Content $sums
    $record = @{schema='okuflow.windows-build.v1';version=$version;sourceCommit=$private;unsignedPreview=$true
        targets=Get-Content (Join-Path $PSScriptRoot 'windows-installer/release_targets.json') -Raw | ConvertFrom-Json
        files=@(Get-OkuFlowAssetFacts @($msi,$zip,$sums))}
    function Write-Build { $record | ConvertTo-Json -Depth 6 | Set-Content (Join-Path $dir build.json) }
    Write-Build
    & $publisher @options | Out-Null
    if ($state.uploads) { throw 'Dry run accessed GitHub.' }
    & $publisher @options -PublicSourceCommit $public -PrepareDraft | Out-Null
    if ($state.published -or ([regex]::Matches($state.draft.body,'Untested')).Count -ne 2 -or
        $state.draft.body.Contains($private)) { throw 'Expected a draft with two untested files and no private commit.' }
    $record.sourceCommit = 'c' * 40
    Write-Build
    Refuses 'Package source'
    $record.sourceCommit = $private
    foreach ($key in 'cuda','hip') {
        $saved = $record.targets.$key
        $record.targets.$key = $saved[1..3]
        Write-Build
        Refuses 'hardware coverage'
        $record.targets.$key = $saved
    }
    Write-Build
    Set-Content $zip 'changed'
    Refuses 'Asset differs'
    Set-Content $zip 'archive'
    $state.diff = 'docs/portable_start_here.txt'
    Refuses 'differs in build'
    $state.diff = 'agents.md'
    foreach ($result in 'Failed','Passed') {
        $path = Join-Path $dir "$result.json"
        $null = New-OkuFlowTestReceipt $private @($msi) 'Installation in VM' $result $path
        $options.TestReceipt = @($path)
        if ($result -eq 'Failed') { Refuses 'matching asset test failed' }
    }
    $state.corrupt = $true
    Refuses 'Uploaded asset hash differs'
    if ($state.published -or $state.uploads -ne 2) { throw 'Unexpected upload or publication.' }
    $state.corrupt = $false
    & $publisher @options -PublicSourceCommit $public -Publish | Out-Null
    if ($state.published -ne 1 -or $state.draft.body -notmatch 'Installation in VM \(Passed\)' -or
        $state.draft.body -notmatch 'zip\*\* . Untested' -or $state.draft.body.Contains($dir)) {
        throw 'Publication did not report exact per-file coverage.'
    }
    Write-Output 'PASS: offline package handoff, optional test coverage, draft verification and publication refusals.'
} finally { Remove-Item -LiteralPath $dir -Recurse -Force }
