#Requires -Version 7.0
# Model the GitHub CLI responses locally. Never contact a remote or publish a release.
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot 'windows-installer/github_draft.ps1')
$version = '1.2.3'
$repo = 'okuflow/okuflow-public'
$assets = foreach ($name in @("OkuFlow-$version-x64.msi","OkuFlow-$version-windows-x64.zip",'SHA256SUMS.txt')) {
    @{name=$name; id="asset-$name"; size=123; digest="sha256:$('a'*64)"; state='uploaded'}
}
$original = @{
    databaseId=1234; isDraft=$true; isPrerelease=$false; tagName="v$version"; targetCommitish='b'*40
    name="OkuFlow $version (unsigned preview)"; body="AMD HIP`nWindows x64"; assets=$assets
} | ConvertTo-Json -Depth 5
$draft = $original | ConvertFrom-Json
$approval = Get-OkuFlowDraftApproval $version $draft
$published = 0
$returnUrl = $false
$tagExists = $false
function git {
    if (($args -join ' ') -cne "ls-remote --tags https://github.com/$repo.git refs/tags/v$version") { throw 'Unexpected Git command.' }
    $script:LASTEXITCODE = 0
    if ($script:tagExists) { 'existing tag' }
}
function gh {
    $script:LASTEXITCODE = 0
    if (($args -join ' ').StartsWith("release view v$version --repo $repo --json ")) {
        return ($script:draft | ConvertTo-Json -Depth 5)
    }
    if (($args -join ' ') -cne "api --method PATCH repos/$repo/releases/1234 -F draft=false -f make_latest=true --jq select(.draft == false) | .html_url") {
        throw 'Unexpected GitHub command.'
    }
    $script:published++
    if ($script:returnUrl) { "https://github.com/$repo/releases/tag/v$version" }
}
foreach ($change in @(
    { $script:draft.body += 'changed' }, { $script:draft.name = "OkuFlow $version" },
    { $script:draft.targetCommitish = 'c'*40 }, { $script:draft.databaseId++ },
    { $script:draft.isDraft = $false }, { $script:draft.isPrerelease = $true },
    { $script:draft.tagName = 'v1.2.4' }, { $script:draft.assets[0].digest = "sha256:$('e'*64)" },
    { $script:draft.assets[1].size++ }, { $script:draft.assets[2].id = 'replaced' },
    { $script:draft.assets[2].name = 'unverified.zip' }, { $script:draft.assets[0].state = 'new' },
    { $script:draft.assets += $script:draft.assets[0] }, { $script:tagExists = $true }
)) {
    $draft = $original | ConvertFrom-Json
    & $change
    $refused = $false
    try { Confirm-OkuFlowGitHubDraft $version $approval } catch { $refused = $true }
    if (!$refused -or $published) { throw "Unsafe promotion after $change" }
}
$tagExists = $false
$draft = $original | ConvertFrom-Json
[Array]::Reverse($draft.assets)
$refused = $false
try { Confirm-OkuFlowGitHubDraft $version $approval } catch { $refused = $true }
if (!$refused -or $published -ne 1) { throw 'Unconfirmed publication was treated as a success.' }
$published = 0
$returnUrl = $true
Confirm-OkuFlowGitHubDraft $version $approval
if ($published -ne 1) { throw 'Verified draft was not promoted exactly once.' }
Write-Host 'PASS GitHub publication from a verified draft, including 15 refusals.'
