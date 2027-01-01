#Requires -Version 7.0
# Optional, local, cross-platform test receipts for OkuFlow release assets.
#
# Builds and publishing never depend on this file. A separate test machine may
# record which exact output assets it exercised, and the publisher may summarize
# whatever receipts it is given. Missing receipts simply leave assets Untested.
#
# A transferable receipt contains only: schema, source commit, check name,
# result, asset file names (no directories), SHA-256, byte counts and a
# self-digest. It never records paths, user names, host names or timestamps.
#
# The self-digest detects accidental edits and naive tampering only; it is not a
# signature. Anyone able to recompute SHA-256 can forge a receipt, so treat
# receipts as tester statements about exact bytes, not as authenticated proof.
#
# Usage (PowerShell 7, any OS):
#   . ./scripts/windows-installer/release_evidence.ps1
#   New-OkuFlowTestReceipt -SourceCommit $sha -Files @('/abs/OkuFlow-1.0.0-x64.msi') `
#       -Check 'MSI install and launch' -Result Passed -OutputPath ./msi-install.receipt.json
#   $summary = @(Get-OkuFlowTestSummary -SourceCommit $sha -Files $allAssets -Receipts $receiptPaths)
#   $summary | ConvertTo-Json -Depth 6
#   Get-OkuFlowReceiptStatus -SourceCommit $sha -Files $allAssets -Receipts $receiptPaths

$script:OkuFlowReceiptSchema = 'okuflow.test-receipt.v1'
$script:OkuFlowReceiptMaxBytes = 65536
$script:OkuFlowReceiptMaxAssets = 256
$script:OkuFlowAssetNamePattern = '^[A-Za-z0-9][A-Za-z0-9._+-]{0,127}$'
$script:OkuFlowCheckNamePattern = '^[A-Za-z0-9](?:[A-Za-z0-9 .,:+()-]{0,78}[A-Za-z0-9.)])?$'
$script:OkuFlowReceiptProperties = @('schema', 'sourceCommit', 'check', 'result', 'assets', 'digest')
$script:OkuFlowAssetProperties = @('name', 'sha256', 'bytes')
$script:OkuFlowResults = @('Passed', 'Failed', 'Skipped')

function ConvertTo-OkuFlowSourceCommit([object]$Value) {
    if ($Value -isnot [string] -or $Value -notmatch '^[0-9a-fA-F]{40}$') {
        throw 'SourceCommit must be a full 40-character hexadecimal commit id.'
    }
    $Value.ToLowerInvariant()
}

function Test-OkuFlowIdentityLeak([string]$Text) {
    # Reject names that embed the local user or machine name as a whole word.
    $identities = @([Environment]::UserName, [Environment]::MachineName,
                    $env:USERNAME, $env:USER, $env:COMPUTERNAME, $env:HOSTNAME) |
        Where-Object { $_ -and $_.Length -ge 2 } | Sort-Object -Unique
    foreach ($identity in $identities) {
        $pattern = '(?<![A-Za-z0-9])' + [regex]::Escape($identity) + '(?![A-Za-z0-9])'
        if ($Text -match $pattern) { return $true }
    }
    $false
}

function Assert-OkuFlowCheckName([object]$Check) {
    if ($Check -isnot [string] -or $Check -cnotmatch $script:OkuFlowCheckNamePattern -or $Check -match '  ') {
        throw 'Check must be 1-80 characters of letters, digits, spaces and .,:+()- with no path separators.'
    }
    if (Test-OkuFlowIdentityLeak $Check) { throw 'Check must not contain the local user or machine name.' }
}

function Get-OkuFlowAssetFacts([string[]]$Files) {
    if (!$Files -or $Files.Count -eq 0) { throw 'Files must list at least one asset.' }
    $facts = [Collections.Generic.List[object]]::new()
    $seen = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($file in $Files) {
        if ([string]::IsNullOrWhiteSpace($file) -or ![IO.Path]::IsPathFullyQualified($file)) {
            throw 'Every asset must be given as a full absolute path.'
        }
        if (![IO.File]::Exists($file)) { throw "Asset file not found: $([IO.Path]::GetFileName($file))" }
        $name = [IO.Path]::GetFileName($file)
        if ($name -cnotmatch $script:OkuFlowAssetNamePattern) {
            throw 'Asset file names must be 1-128 characters of letters, digits and ._+- .'
        }
        if (Test-OkuFlowIdentityLeak $name) { throw 'Asset file names must not contain the local user or machine name.' }
        if (!$seen.Add($name)) { throw "Asset file name is listed twice: $name" }
        # Measure length and hash from one handle so both describe the same bytes.
        $stream = [IO.File]::Open($file, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read)
        try {
            $sha = [Security.Cryptography.SHA256]::Create()
            try { $hash = $sha.ComputeHash($stream) } finally { $sha.Dispose() }
            $bytes = [long]$stream.Length
        } finally { $stream.Dispose() }
        $facts.Add([pscustomobject][ordered]@{
            name   = $name
            sha256 = ([BitConverter]::ToString($hash) -replace '-', '').ToLowerInvariant()
            bytes  = $bytes
        })
    }
    $facts.ToArray()
}

function Sort-OkuFlowAssetsOrdinal([object[]]$Assets) {
    # Culture-independent order so the digest is identical on every OS and locale.
    $items = [Collections.Generic.List[object]]::new()
    foreach ($asset in $Assets) { $items.Add($asset) }
    $items.Sort([Comparison[object]] { param($x, $y) [string]::CompareOrdinal([string]$x.name, [string]$y.name) })
    $items.ToArray()
}

function Get-OkuFlowReceiptDigest([string]$Commit, [string]$Check, [string]$Result, [object[]]$Assets) {
    $builder = [Text.StringBuilder]::new()
    [void]$builder.Append($script:OkuFlowReceiptSchema).Append("`n").Append($Commit).Append("`n")
    [void]$builder.Append($Check).Append("`n").Append($Result).Append("`n")
    foreach ($asset in (Sort-OkuFlowAssetsOrdinal $Assets)) {
        [void]$builder.Append($asset.name).Append("`t").Append($asset.sha256).Append("`t")
        [void]$builder.Append($asset.bytes.ToString([Globalization.CultureInfo]::InvariantCulture)).Append("`n")
    }
    $sha = [Security.Cryptography.SHA256]::Create()
    try { $hash = $sha.ComputeHash([Text.UTF8Encoding]::new($false).GetBytes($builder.ToString())) }
    finally { $sha.Dispose() }
    ([BitConverter]::ToString($hash) -replace '-', '').ToLowerInvariant()
}

function New-OkuFlowTestReceipt {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$SourceCommit,
        [Parameter(Mandatory)][string[]]$Files,
        [Parameter(Mandatory)][string]$Check,
        [Parameter(Mandatory)][ValidateSet('Passed', 'Failed', 'Skipped')][string]$Result,
        [Parameter(Mandatory)][string]$OutputPath
    )
    Set-StrictMode -Version 3.0
    $commit = ConvertTo-OkuFlowSourceCommit $SourceCommit
    Assert-OkuFlowCheckName $Check
    $Result = $script:OkuFlowResults | Where-Object { $_ -eq $Result } | Select-Object -First 1
    $assets = @(Sort-OkuFlowAssetsOrdinal @(Get-OkuFlowAssetFacts $Files))
    if ($assets.Count -gt $script:OkuFlowReceiptMaxAssets) { throw 'A receipt may list at most 256 assets.' }

    $target = $PSCmdlet.GetUnresolvedProviderPathFromPSPath($OutputPath)
    if ([IO.Path]::GetExtension($target) -ne '.json') { throw 'OutputPath must end in .json.' }
    if ([IO.File]::Exists($target) -or [IO.Directory]::Exists($target)) { throw 'OutputPath already exists; receipts are never overwritten.' }
    $parent = [IO.Path]::GetDirectoryName($target)
    if (![IO.Directory]::Exists($parent)) { throw 'OutputPath directory does not exist.' }

    $receipt = [ordered]@{
        schema       = $script:OkuFlowReceiptSchema
        sourceCommit = $commit
        check        = $Check
        result       = $Result
        assets       = @($assets | ForEach-Object { [ordered]@{ name = $_.name; sha256 = $_.sha256; bytes = $_.bytes } })
        digest       = Get-OkuFlowReceiptDigest $commit $Check $Result $assets
    }
    $json = ($receipt | ConvertTo-Json -Depth 5) -replace "`r`n", "`n"
    $payload = [Text.UTF8Encoding]::new($false).GetBytes($json + "`n")
    # CreateNew refuses to replace a file that appeared after the existence check.
    $stream = [IO.File]::Open($target, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try { $stream.Write($payload, 0, $payload.Length) } finally { $stream.Dispose() }
    [pscustomobject][ordered]@{
        check  = $Check
        result = $Result
        assets = @($assets | ForEach-Object { $_.name })
        digest = $receipt.digest
    }
}

function Read-OkuFlowReceipt([string]$Path) {
    # Returns @{ ok; reason; receipt }. Reasons are a fixed vocabulary so they are
    # safe to publish; receipt content is never echoed on failure.
    $fail = { param($reason) [pscustomobject]@{ ok = $false; reason = $reason; receipt = $null } }
    if ([string]::IsNullOrWhiteSpace($Path) -or ![IO.File]::Exists($Path)) { return & $fail 'NotFound' }
    $info = [IO.FileInfo]::new($Path)
    if ($info.Length -gt $script:OkuFlowReceiptMaxBytes) { return & $fail 'TooLarge' }
    try {
        $text = [Text.UTF8Encoding]::new($false, $true).GetString([IO.File]::ReadAllBytes($Path))
    } catch { return & $fail 'InvalidEncoding' }
    if ($text.Length -gt 0 -and $text[0] -eq [char]0xFEFF) { $text = $text.Substring(1) }
    $options = [Text.Json.JsonDocumentOptions]::new()
    $options.MaxDepth = 8
    try { $document = [Text.Json.JsonDocument]::Parse($text, $options) }
    catch { return & $fail 'InvalidJson' }
    try {
        $root = $document.RootElement
        if ($root.ValueKind -ne [Text.Json.JsonValueKind]::Object) { return & $fail 'InvalidStructure' }
        $fields = @{}
        foreach ($property in $root.EnumerateObject()) {
            if ($script:OkuFlowReceiptProperties -cnotcontains $property.Name) { return & $fail 'UnexpectedProperty' }
            if ($fields.ContainsKey($property.Name)) { return & $fail 'DuplicateProperty' }
            $fields[$property.Name] = $property.Value
        }
        foreach ($name in $script:OkuFlowReceiptProperties) {
            if (!$fields.ContainsKey($name)) { return & $fail 'MissingProperty' }
        }
        foreach ($name in @('schema', 'sourceCommit', 'check', 'result', 'digest')) {
            if ($fields[$name].ValueKind -ne [Text.Json.JsonValueKind]::String) { return & $fail 'InvalidStructure' }
        }
        $schema = $fields['schema'].GetString()
        if ($schema -cne $script:OkuFlowReceiptSchema) { return & $fail 'UnsupportedSchema' }
        $commit = $fields['sourceCommit'].GetString()
        if ($commit -cnotmatch '^[0-9a-f]{40}$') { return & $fail 'InvalidCommit' }
        $check = $fields['check'].GetString()
        if ($check -cnotmatch $script:OkuFlowCheckNamePattern -or $check -match '  ') { return & $fail 'InvalidCheck' }
        $result = $fields['result'].GetString()
        if ($script:OkuFlowResults -cnotcontains $result) { return & $fail 'InvalidResult' }
        $digest = $fields['digest'].GetString()
        if ($digest -cnotmatch '^[0-9a-f]{64}$') { return & $fail 'InvalidDigest' }
        $assetsElement = $fields['assets']
        if ($assetsElement.ValueKind -ne [Text.Json.JsonValueKind]::Array) { return & $fail 'InvalidStructure' }
        $count = $assetsElement.GetArrayLength()
        if ($count -lt 1 -or $count -gt $script:OkuFlowReceiptMaxAssets) { return & $fail 'InvalidAssets' }
        $assets = [Collections.Generic.List[object]]::new()
        $names = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
        foreach ($item in $assetsElement.EnumerateArray()) {
            if ($item.ValueKind -ne [Text.Json.JsonValueKind]::Object) { return & $fail 'InvalidAssets' }
            $entry = @{}
            foreach ($property in $item.EnumerateObject()) {
                if ($script:OkuFlowAssetProperties -cnotcontains $property.Name) { return & $fail 'UnexpectedProperty' }
                if ($entry.ContainsKey($property.Name)) { return & $fail 'DuplicateProperty' }
                $entry[$property.Name] = $property.Value
            }
            foreach ($name in $script:OkuFlowAssetProperties) {
                if (!$entry.ContainsKey($name)) { return & $fail 'MissingProperty' }
            }
            if ($entry['name'].ValueKind -ne [Text.Json.JsonValueKind]::String -or
                $entry['sha256'].ValueKind -ne [Text.Json.JsonValueKind]::String -or
                $entry['bytes'].ValueKind -ne [Text.Json.JsonValueKind]::Number) { return & $fail 'InvalidAssets' }
            $assetName = $entry['name'].GetString()
            $assetSha = $entry['sha256'].GetString()
            $rawBytes = $entry['bytes'].GetRawText()
            [long]$assetBytes = 0
            if ($assetName -cnotmatch $script:OkuFlowAssetNamePattern -or $assetSha -cnotmatch '^[0-9a-f]{64}$' -or
                $rawBytes -cnotmatch '^(0|[1-9][0-9]{0,17})$' -or !$entry['bytes'].TryGetInt64([ref]$assetBytes)) {
                return & $fail 'InvalidAssets'
            }
            if (!$names.Add($assetName)) { return & $fail 'InvalidAssets' }
            $assets.Add([pscustomobject][ordered]@{ name = $assetName; sha256 = $assetSha; bytes = $assetBytes })
        }
        if ((Get-OkuFlowReceiptDigest $commit $check $result $assets.ToArray()) -cne $digest) { return & $fail 'DigestMismatch' }
        [pscustomobject]@{
            ok      = $true
            reason  = $null
            receipt = [pscustomobject][ordered]@{
                sourceCommit = $commit; check = $check; result = $result; assets = $assets.ToArray(); digest = $digest
            }
        }
    } finally { $document.Dispose() }
}

function Get-OkuFlowReceiptEvaluation([string]$Commit, [object[]]$Facts, [string[]]$Receipts) {
    $byName = @{}
    foreach ($fact in $Facts) { $byName[$fact.name] = $fact }
    $index = 0
    foreach ($path in @($Receipts)) {
        $index++
        $status = [ordered]@{ receipt = $index; status = $null; reason = $null; check = $null; result = $null; assets = @() }
        if ([string]::IsNullOrWhiteSpace($path) -or ![IO.File]::Exists($path)) {
            $status.status = 'Missing'; $status.reason = 'NotFound'
            [pscustomobject]$status; continue
        }
        $read = Read-OkuFlowReceipt $path
        if (!$read.ok) {
            $status.status = 'Malformed'; $status.reason = $read.reason
            [pscustomobject]$status; continue
        }
        $receipt = $read.receipt
        $status.check = $receipt.check
        $status.result = $receipt.result
        $status.assets = @($receipt.assets | ForEach-Object { $_.name })
        $reason = $null
        if ($receipt.sourceCommit -cne $Commit) { $reason = 'CommitMismatch' }
        else {
            foreach ($asset in $receipt.assets) {
                $fact = $byName[$asset.name]
                # Lookup is case-insensitive; require the exact published spelling.
                if ($null -eq $fact -or $fact.name -cne $asset.name) { $reason = 'AssetNotInRelease'; break }
                if ($fact.sha256 -cne $asset.sha256 -or $fact.bytes -ne $asset.bytes) { $reason = 'HashMismatch'; break }
            }
        }
        # A receipt is accepted whole or not at all: a test of a set of files says
        # nothing reliable about one of them once any other member differs.
        if ($reason) { $status.status = 'Mismatched'; $status.reason = $reason }
        else { $status.status = 'Accepted' }
        [pscustomobject]$status
    }
}

function Get-OkuFlowReceiptStatus {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$SourceCommit,
        [Parameter(Mandatory)][string[]]$Files,
        [string[]]$Receipts = @()
    )
    Set-StrictMode -Version 3.0
    $commit = ConvertTo-OkuFlowSourceCommit $SourceCommit
    $facts = @(Get-OkuFlowAssetFacts $Files)
    $resolved = @($Receipts | Where-Object { $null -ne $_ } | ForEach-Object {
        if ([string]::IsNullOrWhiteSpace($_)) { '' } else { $PSCmdlet.GetUnresolvedProviderPathFromPSPath($_) } })
    Get-OkuFlowReceiptEvaluation $commit $facts $resolved
}

function Get-OkuFlowTestSummary {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$SourceCommit,
        [Parameter(Mandatory)][string[]]$Files,
        [string[]]$Receipts = @()
    )
    Set-StrictMode -Version 3.0
    $commit = ConvertTo-OkuFlowSourceCommit $SourceCommit
    $facts = @(Get-OkuFlowAssetFacts $Files)
    $resolved = @($Receipts | Where-Object { $null -ne $_ } | ForEach-Object {
        if ([string]::IsNullOrWhiteSpace($_)) { '' } else { $PSCmdlet.GetUnresolvedProviderPathFromPSPath($_) } })
    $evaluations = @(Get-OkuFlowReceiptEvaluation $commit $facts $resolved)
    foreach ($evaluation in $evaluations) {
        if ($evaluation.status -in @('Missing', 'Malformed')) {
            Write-Warning "Receipt #$($evaluation.receipt) ignored: $($evaluation.status) ($($evaluation.reason))."
        } elseif ($evaluation.status -eq 'Mismatched') {
            Write-Warning "Receipt #$($evaluation.receipt) ignored: Mismatched ($($evaluation.reason))."
        }
    }
    foreach ($fact in $facts) {
        $accepted = @($evaluations | Where-Object { $_.status -eq 'Accepted' -and $_.assets -ccontains $fact.name })
        $checks = @($accepted | Sort-Object -Property check, result -Unique -CaseSensitive | ForEach-Object {
            [pscustomobject][ordered]@{ name = $_.check; result = $_.result }
        })
        $rejected = @($evaluations | Where-Object { $_.status -eq 'Mismatched' -and $_.assets -ccontains $fact.name } |
            ForEach-Object {
                [pscustomobject][ordered]@{ receipt = $_.receipt; check = $_.check; result = $_.result; reason = $_.reason }
            })
        $state = if (@($checks | Where-Object result -eq 'Failed').Count) { 'Failed' }
                 elseif (@($checks | Where-Object result -eq 'Passed').Count) { 'Passed' }
                 else { 'Untested' }
        [pscustomobject][ordered]@{
            name     = $fact.name
            sha256   = $fact.sha256
            bytes    = $fact.bytes
            state    = $state
            checks   = $checks
            rejected = $rejected
        }
    }
}
