# The validated build can leave a draft for publication from any machine.
# Bind its exact identity, public source, notes and all three asset digests.
$script:OkuFlowGitHubRepository = 'okuflow/okuflow-public'

function Get-OkuFlowTextDigest([string]$Text) {
    [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData(
        [Text.Encoding]::UTF8.GetBytes($Text))).ToLowerInvariant()
}

function Get-OkuFlowDraftApproval([string]$Version, $Draft) {
    if ($Draft.isDraft -isnot [bool] -or !$Draft.isDraft -or $Draft.isPrerelease -ne $false -or
        $Draft.tagName -cne "v$Version" -or $Draft.targetCommitish -cnotmatch '^[a-f0-9]{40}$' -or
        $Draft.databaseId -notmatch '^[1-9][0-9]+$' -or !$Draft.body -or
        $Draft.name -cnotin @("OkuFlow $Version", "OkuFlow $Version (unsigned preview)") -or
        @($Draft.assets).Count -ne 3) { throw 'Expected the verified OkuFlow draft and its three assets.' }
    $fields = @($script:OkuFlowGitHubRepository, $Draft.databaseId, $Draft.tagName, $Draft.targetCommitish,
        $Draft.name, (Get-OkuFlowTextDigest $Draft.body))
    foreach ($name in @("OkuFlow-$Version-x64.msi", "OkuFlow-$Version-windows-x64.zip", 'SHA256SUMS.txt')) {
        $items = @($Draft.assets | Where-Object name -CEQ $name)
        if ($items.Count -ne 1 -or $items[0].state -cne 'uploaded' -or $items[0].size -le 0 -or
            !$items[0].id -or $items[0].digest -cnotmatch '^sha256:[a-f0-9]{64}$') {
            throw "Missing or incomplete draft asset $name."
        }
        $fields += @($name, $items[0].id, $items[0].size, $items[0].digest)
    }
    Get-OkuFlowTextDigest ($fields -join "`n")
}

function Read-OkuFlowGitHubDraft([string]$Version) {
    $json = & gh release view "v$Version" --repo $script:OkuFlowGitHubRepository --json databaseId,isDraft,isPrerelease,tagName,targetCommitish,name,body,assets
    if ($LASTEXITCODE -ne 0) { throw "Could not read the GitHub draft for v$Version." }
    ($json -join "`n") | ConvertFrom-Json
}

function Confirm-OkuFlowGitHubDraft([string]$Version, [string]$ApprovalSha256) {
    $repo = $script:OkuFlowGitHubRepository
    $tag = "v$Version"
    $existing = @(& git ls-remote --tags "https://github.com/$repo.git" "refs/tags/$tag")
    if ($LASTEXITCODE -ne 0 -or $existing.Count) { throw "Cannot confirm $tag is unused. No publication attempted." }
    $draft = Read-OkuFlowGitHubDraft $Version
    if ((Get-OkuFlowDraftApproval $Version $draft) -cne $ApprovalSha256) {
        throw 'Draft identity, public source, notes or assets differ from the verified release.'
    }
    # Address the exact verified draft even if someone creates another draft for this tag.
    $url = & gh api --method PATCH "repos/$repo/releases/$($draft.databaseId)" -F draft=false -f make_latest=true --jq 'select(.draft == false) | .html_url'
    if ($LASTEXITCODE -ne 0 -or $url -cne "https://github.com/$repo/releases/tag/$tag") {
        throw 'Publication was not confirmed. Inspect the existing release before retrying.'
    }
    $url
}
