#Requires -Version 7.0
# Offline regression for the optional release test-receipt library. Cross-platform.
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 3.0
. (Join-Path $PSScriptRoot 'windows-installer/release_evidence.ps1')

$commit = '0123456789abcdef0123456789abcdef01234567'
$otherCommit = 'fedcba9876543210fedcba9876543210fedcba98'
# A directory name that would be easy to spot if it ever leaked into a receipt.
$work = Join-Path ([IO.Path]::GetTempPath()) ("okuflow receipt-leakcanary-" + [Guid]::NewGuid().ToString('N'))
$assertions = 0

function Assert-True([bool]$Condition, [string]$Message) {
    if (!$Condition) { throw "FAIL: $Message" }
    $script:assertions++
}

function Assert-Throws([scriptblock]$Action, [string]$Message) {
    $threw = $false
    try { & $Action | Out-Null } catch { $threw = $true }
    Assert-True $threw $Message
}

function Write-Bytes([string]$Path, [string]$Text) {
    [IO.File]::WriteAllBytes($Path, [Text.UTF8Encoding]::new($false).GetBytes($Text))
}

function Get-Asset([object[]]$Summary, [string]$Name) {
    $found = @($Summary | Where-Object name -ceq $Name)
    Assert-True ($found.Count -eq 1) "summary contains exactly one $Name"
    $found[0]
}

function Get-Summary([string[]]$Files, [string[]]$Receipts) {
    @(Get-OkuFlowTestSummary -SourceCommit $commit -Files $Files -Receipts $Receipts -WarningAction SilentlyContinue)
}

function Get-Status([string[]]$Files, [string[]]$Receipts) {
    @(Get-OkuFlowReceiptStatus -SourceCommit $commit -Files $Files -Receipts $Receipts)
}

try {
    $build = Join-Path $work 'build'
    $tester = Join-Path $work 'tester'
    $inbox = Join-Path $work 'receipts'
    foreach ($dir in @($build, $tester, $inbox)) { [void][IO.Directory]::CreateDirectory($dir) }

    $msi = Join-Path $build 'OkuFlow-1.2.3-x64.msi'
    $zip = Join-Path $build 'OkuFlow-1.2.3-windows-x64.zip'
    $msix = Join-Path $build 'OkuFlow-1.2.3-x64-review.msix'
    Write-Bytes $msi 'msi payload v1'
    Write-Bytes $zip 'zip payload v1'
    Write-Bytes $msix 'msix payload v1'
    $release = @($msi, $zip, $msix)

    # The tester machine holds byte-identical copies in its own directory.
    $testerMsi = Join-Path $tester 'OkuFlow-1.2.3-x64.msi'
    $testerZip = Join-Path $tester 'OkuFlow-1.2.3-windows-x64.zip'
    Copy-Item $msi $testerMsi
    Copy-Item $zip $testerZip

    # --- No receipts at all is permitted: everything is Untested, nothing throws.
    $summary = Get-Summary $release @()
    Assert-True ($summary.Count -eq 3) 'one summary object per asset'
    Assert-True (@($summary | Where-Object state -ne 'Untested').Count -eq 0) 'absent receipts leave all assets Untested'
    $noReceipts = @(Get-OkuFlowTestSummary -SourceCommit $commit -Files $release)
    Assert-True ($noReceipts.Count -eq 3) 'Receipts parameter is optional'
    $first = Get-Asset $summary 'OkuFlow-1.2.3-x64.msi'
    $expectedSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $msi).Hash.ToLowerInvariant()
    Assert-True ($first.sha256 -ceq $expectedSha) 'summary sha256 matches the asset'
    Assert-True ($first.bytes -eq (Get-Item $msi).Length) 'summary byte count matches the asset'
    Assert-True ($first.checks.Count -eq 0 -and $first.rejected.Count -eq 0) 'no checks without receipts'

    # --- One tested, one untested.
    $installReceipt = Join-Path $inbox 'install.json'
    $created = New-OkuFlowTestReceipt -SourceCommit $commit.ToUpperInvariant() -Files @($testerMsi) `
        -Check 'MSI install and launch' -Result passed -OutputPath $installReceipt
    Assert-True ($created.result -ceq 'Passed' -and $created.assets -ceq 'OkuFlow-1.2.3-x64.msi') 'receipt creation returns a safe summary'
    $summary = Get-Summary $release @($installReceipt)
    Assert-True ((Get-Asset $summary 'OkuFlow-1.2.3-x64.msi').state -ceq 'Passed') 'tested MSI is Passed'
    Assert-True ((Get-Asset $summary 'OkuFlow-1.2.3-windows-x64.zip').state -ceq 'Untested') 'untested ZIP stays Untested'
    Assert-True ((Get-Asset $summary 'OkuFlow-1.2.3-x64-review.msix').state -ceq 'Untested') 'untested MSIX stays Untested'
    $msiChecks = (Get-Asset $summary 'OkuFlow-1.2.3-x64.msi').checks
    Assert-True ($msiChecks.Count -eq 1 -and $msiChecks[0].name -ceq 'MSI install and launch' -and $msiChecks[0].result -ceq 'Passed') 'check name and result are reported'

    # --- Transferable receipt has no paths, user or machine information.
    $raw = [IO.File]::ReadAllText($installReceipt)
    Assert-True ($raw -notmatch 'leakcanary' -and $raw -notmatch '[\\/]') 'receipt contains no directory or path separators'
    foreach ($identity in @([Environment]::UserName, [Environment]::MachineName) | Where-Object { $_.Length -ge 2 }) {
        $pattern = '(?<![A-Za-z0-9])' + [regex]::Escape($identity) + '(?![A-Za-z0-9])'
        Assert-True ($raw -notmatch $pattern) 'receipt contains no user or machine name'
    }
    $parsed = $raw | ConvertFrom-Json
    Assert-True ((@($parsed.PSObject.Properties.Name) -join ',') -ceq 'schema,sourceCommit,check,result,assets,digest') 'receipt has only the documented fields'
    Assert-True ((@($parsed.assets[0].PSObject.Properties.Name) -join ',') -ceq 'name,sha256,bytes') 'receipt assets have only the documented fields'
    Assert-True ($parsed.sourceCommit -ceq $commit) 'commit is normalized to lowercase'

    # --- Optional skipped: a skipped-only receipt means Untested, but is still listed.
    $skipReceipt = Join-Path $inbox 'skip.json'
    New-OkuFlowTestReceipt -SourceCommit $commit -Files @($testerZip) -Check 'Portable ZIP smoke' `
        -Result Skipped -OutputPath $skipReceipt | Out-Null
    $summary = Get-Summary $release @($installReceipt, $skipReceipt)
    $zipEntry = Get-Asset $summary 'OkuFlow-1.2.3-windows-x64.zip'
    Assert-True ($zipEntry.state -ceq 'Untested') 'skipped-only asset is Untested'
    Assert-True ($zipEntry.checks.Count -eq 1 -and $zipEntry.checks[0].result -ceq 'Skipped') 'skipped check stays visible'

    # --- Failed dominates Passed; duplicate receipts do not duplicate checks.
    $failReceipt = Join-Path $inbox 'fail.json'
    New-OkuFlowTestReceipt -SourceCommit $commit -Files @($testerMsi, $testerZip) -Check 'Upgrade from 1.2.2' `
        -Result Failed -OutputPath $failReceipt | Out-Null
    $summary = Get-Summary $release @($installReceipt, $installReceipt, $skipReceipt, $failReceipt)
    $msiEntry = Get-Asset $summary 'OkuFlow-1.2.3-x64.msi'
    Assert-True ($msiEntry.state -ceq 'Failed') 'any failed check marks the asset Failed'
    Assert-True ($msiEntry.checks.Count -eq 2) 'identical receipts are reported once'
    Assert-True ((Get-Asset $summary 'OkuFlow-1.2.3-windows-x64.zip').state -ceq 'Failed') 'multi-asset receipt covers every listed asset'

    # --- Same filename, different bytes: never claim coverage.
    $staleDir = Join-Path $work 'stale'
    [void][IO.Directory]::CreateDirectory($staleDir)
    $staleMsi = Join-Path $staleDir 'OkuFlow-1.2.3-x64.msi'
    Write-Bytes $staleMsi 'msi payload v0 - older build'
    $staleReceipt = Join-Path $inbox 'stale.json'
    New-OkuFlowTestReceipt -SourceCommit $commit -Files @($staleMsi) -Check 'MSI install and launch' `
        -Result Passed -OutputPath $staleReceipt | Out-Null
    $summary = Get-Summary $release @($staleReceipt)
    $msiEntry = Get-Asset $summary 'OkuFlow-1.2.3-x64.msi'
    Assert-True ($msiEntry.state -ceq 'Untested' -and $msiEntry.checks.Count -eq 0) 'different bytes with the same name are not coverage'
    Assert-True ($msiEntry.rejected.Count -eq 1 -and $msiEntry.rejected[0].reason -ceq 'HashMismatch') 'different bytes are reported as HashMismatch'
    Write-Bytes $staleMsi 'msi payload v2'   # same length as v1, different bytes
    $same = [IO.File]::ReadAllBytes($staleMsi).Length -eq [IO.File]::ReadAllBytes($msi).Length
    $sameLengthReceipt = Join-Path $inbox 'same-length.json'
    New-OkuFlowTestReceipt -SourceCommit $commit -Files @($staleMsi) -Check 'MSI install and launch' `
        -Result Passed -OutputPath $sameLengthReceipt | Out-Null
    $status = Get-Status $release @($sameLengthReceipt)
    Assert-True ($same -and $status[0].status -ceq 'Mismatched' -and $status[0].reason -ceq 'HashMismatch') 'same size but different bytes is HashMismatch'

    # --- Asset rebuilt after it was tested: the old receipt no longer counts.
    $rebuiltDir = Join-Path $work 'rebuilt'
    [void][IO.Directory]::CreateDirectory($rebuiltDir)
    $rebuiltMsi = Join-Path $rebuiltDir 'OkuFlow-1.2.3-x64.msi'
    Write-Bytes $rebuiltMsi 'msi payload v1 rebuilt'
    $summary = Get-Summary @($rebuiltMsi, $zip, $msix) @($installReceipt)
    Assert-True ((Get-Asset $summary 'OkuFlow-1.2.3-x64.msi').state -ceq 'Untested') 'rebuilt asset loses old coverage'

    # --- Different commit: never claim coverage.
    $otherReceipt = Join-Path $inbox 'other-commit.json'
    New-OkuFlowTestReceipt -SourceCommit $otherCommit -Files @($testerMsi) -Check 'MSI install and launch' `
        -Result Passed -OutputPath $otherReceipt | Out-Null
    $summary = Get-Summary $release @($otherReceipt)
    $msiEntry = Get-Asset $summary 'OkuFlow-1.2.3-x64.msi'
    Assert-True ($msiEntry.state -ceq 'Untested' -and $msiEntry.rejected[0].reason -ceq 'CommitMismatch') 'other-commit receipt is CommitMismatch'

    # --- A receipt naming an asset outside the release set is rejected whole.
    $extra = Join-Path $tester 'helper-tool.exe'
    Write-Bytes $extra 'helper'
    $extraReceipt = Join-Path $inbox 'extra.json'
    New-OkuFlowTestReceipt -SourceCommit $commit -Files @($testerMsi, $extra) -Check 'MSI with helper' `
        -Result Passed -OutputPath $extraReceipt | Out-Null
    $summary = Get-Summary $release @($extraReceipt)
    $msiEntry = Get-Asset $summary 'OkuFlow-1.2.3-x64.msi'
    Assert-True ($msiEntry.state -ceq 'Untested' -and $msiEntry.rejected[0].reason -ceq 'AssetNotInRelease') 'unknown co-tested asset rejects the receipt'
    $caseReceipt = Join-Path $inbox 'case.json'
    $caseDir = Join-Path $work 'case'
    [void][IO.Directory]::CreateDirectory($caseDir)
    $caseMsi = Join-Path $caseDir 'okuflow-1.2.3-X64.msi'
    Copy-Item $msi $caseMsi
    New-OkuFlowTestReceipt -SourceCommit $commit -Files @($caseMsi) -Check 'Case variant' -Result Passed `
        -OutputPath $caseReceipt | Out-Null
    $status = Get-Status $release @($caseReceipt)
    Assert-True ($status[0].status -ceq 'Mismatched' -and $status[0].reason -ceq 'AssetNotInRelease') 'asset names must match exactly, including case'

    # --- Missing receipt path: reported, not fatal, not coverage.
    $missing = Join-Path $inbox 'never-arrived.json'
    $warnings = @()
    $summary = @(Get-OkuFlowTestSummary -SourceCommit $commit -Files $release -Receipts @($missing, $installReceipt) `
        -WarningVariable warnings -WarningAction SilentlyContinue)
    Assert-True ((Get-Asset $summary 'OkuFlow-1.2.3-x64.msi').state -ceq 'Passed') 'a missing receipt does not hide valid ones'
    Assert-True ($warnings.Count -eq 1 -and "$($warnings[0])" -match 'Receipt #1 ignored: Missing') 'missing receipt produces a warning'
    Assert-True ("$($warnings[0])" -notmatch 'leakcanary|never-arrived') 'warnings do not echo receipt paths'
    $status = Get-Status $release @($missing)
    Assert-True ($status[0].status -ceq 'Missing' -and $status[0].receipt -eq 1) 'missing receipt status'

    # --- Tampering and malformed evidence.
    $base = [IO.File]::ReadAllText($failReceipt)
    $cases = [ordered]@{}
    $cases['DigestMismatch-result'] = $base -replace '"result": "Failed"', '"result": "Passed"'
    $cases['DigestMismatch-hash'] = $base -replace '"sha256": "[0-9a-f]{64}"', ('"sha256": "' + ('a' * 64) + '"')
    $cases['DigestMismatch-commit'] = $base -replace $commit, $otherCommit
    $cases['DigestMismatch-bytes'] = $base -replace '"bytes": (\d+)', '"bytes": 999'
    $cases['InvalidJson'] = $base.Substring(0, $base.Length - 5)
    $cases['InvalidJson-garbage'] = 'not json at all'
    $cases['InvalidEncoding'] = $null
    $cases['UnexpectedProperty'] = $base -replace '"check":', '"host": "DESKTOP-X", "check":'
    $cases['UnexpectedProperty-asset'] = $base -replace '"name":', '"path": "C:/Users/x/a.msi", "name":'
    $cases['DuplicateProperty'] = $base -replace '"result": "Failed"', '"result": "Failed", "result": "Passed"'
    $cases['MissingProperty'] = $base -replace ',\s*"digest": "[0-9a-f]{64}"', ''
    $cases['UnsupportedSchema'] = $base -replace 'okuflow\.test-receipt\.v1', 'okuflow.test-receipt.v2'
    $cases['InvalidCheck'] = $base -replace 'Upgrade from 1.2.2', 'C:\\\\Users\\\\x'
    $cases['InvalidResult'] = $base -replace '"result": "Failed"', '"result": "Untested"'
    $cases['InvalidStructure'] = '[]'
    $cases['InvalidAssets-empty'] = $base -replace '(?s)"assets": \[.*\],', '"assets": [],'
    $cases['InvalidAssets-fraction'] = $base -replace '"bytes": (\d+)', '"bytes": 14.0'
    $cases['InvalidAssets-name'] = $base -replace '"name": "OkuFlow-1.2.3-x64.msi"', '"name": "../OkuFlow-1.2.3-x64.msi"'
    $cases['TooLarge'] = $base + (' ' * 70000)
    $i = 0
    foreach ($key in $cases.Keys) {
        $i++
        $path = Join-Path $inbox "tampered-$i.json"
        if ($key -eq 'InvalidEncoding') { [IO.File]::WriteAllBytes($path, [byte[]](0x7B, 0xFF, 0xFE, 0x7D)) }
        else { Write-Bytes $path $cases[$key] }
        $status = Get-Status $release @($path)
        $expected = ($key -split '-')[0]
        Assert-True ($status[0].status -ceq 'Malformed') "$key is Malformed"
        Assert-True ($status[0].reason -ceq $expected) "$key reports $expected (got $($status[0].reason))"
        Assert-True ($null -eq $status[0].check -and $status[0].assets.Count -eq 0) "$key echoes no receipt content"
        $summary = Get-Summary $release @($path)
        Assert-True (@($summary | Where-Object state -ne 'Untested').Count -eq 0) "$key grants no coverage"
        Assert-True (@($summary | Where-Object { $_.rejected.Count -gt 0 }).Count -eq 0) "$key is not attributed to any asset"
    }

    # A re-sealed forgery that smuggles identifying fields is still rejected by the
    # strict field set, even though its digest is internally consistent.
    $forged = $base | ConvertFrom-Json
    $forged | Add-Member -NotePropertyName machine -NotePropertyValue 'DESKTOP-X'
    $forged.digest = Get-OkuFlowReceiptDigest $forged.sourceCommit $forged.check $forged.result @($forged.assets)
    $forgedPath = Join-Path $inbox 'forged.json'
    Write-Bytes $forgedPath ($forged | ConvertTo-Json -Depth 5)
    $status = Get-Status $release @($forgedPath)
    Assert-True ($status[0].status -ceq 'Malformed' -and $status[0].reason -ceq 'UnexpectedProperty') 're-sealed receipt with extra fields rejected'
    $bom = Join-Path $inbox 'bom.json'
    [IO.File]::WriteAllBytes($bom, [byte[]](0xEF, 0xBB, 0xBF) + [IO.File]::ReadAllBytes($installReceipt))
    Assert-True ((Get-Status $release @($bom))[0].status -ceq 'Accepted') 'a UTF-8 BOM added by an editor is tolerated'

    # --- Mixed batch: statuses are distinguished per receipt, in input order.
    $status = Get-Status $release @($installReceipt, $staleReceipt, $otherReceipt, (Join-Path $inbox 'tampered-1.json'), $missing, $skipReceipt)
    $statusLine = ($status | ForEach-Object { "$($_.receipt):$($_.status)" }) -join ' '
    Assert-True ($statusLine -ceq '1:Accepted 2:Mismatched 3:Mismatched 4:Malformed 5:Missing 6:Accepted') "receipt statuses distinguished ($statusLine)"

    # --- JSON-ready and release-notes-safe output.
    $summary = Get-Summary $release @($installReceipt, $skipReceipt, $staleReceipt, (Join-Path $inbox 'tampered-1.json'))
    $json = $summary | ConvertTo-Json -Depth 6
    Assert-True ($json -notmatch 'leakcanary' -and $json -notmatch '[\\/]') 'summary JSON contains no paths'
    $roundTrip = @($json | ConvertFrom-Json)
    Assert-True ($roundTrip.Count -eq 3) 'summary round-trips through JSON'
    foreach ($entry in $roundTrip) {
        Assert-True ((@($entry.PSObject.Properties.Name) -join ',') -ceq 'name,sha256,bytes,state,checks,rejected') 'summary field order is stable'
        Assert-True ($entry.checks -is [array] -and $entry.rejected -is [array]) 'checks and rejected stay arrays in JSON'
    }
    $msiJson = $roundTrip | Where-Object name -ceq 'OkuFlow-1.2.3-x64.msi'
    Assert-True ($msiJson.checks.Count -eq 1 -and $msiJson.checks[0].name -ceq 'MSI install and launch') 'single check serializes as one-element array'
    $statusJson = (Get-Status $release @($installReceipt, $missing)) | ConvertTo-Json -Depth 4
    Assert-True ($statusJson -notmatch 'leakcanary|never-arrived|[\\/]') 'receipt status JSON contains no paths'

    # --- Input validation on receipt creation.
    $fresh = Join-Path $inbox 'fresh.json'
    Assert-Throws { New-OkuFlowTestReceipt -SourceCommit 'abc123' -Files @($testerMsi) -Check 'X' -Result Passed -OutputPath $fresh } 'short commit rejected'
    Assert-Throws { New-OkuFlowTestReceipt -SourceCommit ('g' * 40) -Files @($testerMsi) -Check 'X' -Result Passed -OutputPath $fresh } 'non-hex commit rejected'
    Assert-Throws { New-OkuFlowTestReceipt -SourceCommit $commit -Files @('OkuFlow-1.2.3-x64.msi') -Check 'X' -Result Passed -OutputPath $fresh } 'relative asset path rejected'
    Assert-Throws { New-OkuFlowTestReceipt -SourceCommit $commit -Files @((Join-Path $tester 'absent.msi')) -Check 'X' -Result Passed -OutputPath $fresh } 'missing asset rejected'
    Assert-Throws { New-OkuFlowTestReceipt -SourceCommit $commit -Files @($testerMsi, $testerMsi) -Check 'X' -Result Passed -OutputPath $fresh } 'duplicate asset rejected'
    Assert-Throws { New-OkuFlowTestReceipt -SourceCommit $commit -Files @($testerMsi, $msi) -Check 'X' -Result Passed -OutputPath $fresh } 'same asset name from two folders rejected'
    Assert-Throws { New-OkuFlowTestReceipt -SourceCommit $commit -Files @($testerMsi) -Check 'X' -Result Untested -OutputPath $fresh } 'Untested is not a recordable result'
    foreach ($badCheck in @('', ' lead', 'C:\Users\tester\log', '/home/tester', 'a|b', '<b>x</b>', 'two  spaces', ('x' * 81),
                            "Tested on $([Environment]::MachineName)", "by $([Environment]::UserName)")) {
        Assert-Throws { New-OkuFlowTestReceipt -SourceCommit $commit -Files @($testerMsi) -Check $badCheck -Result Passed -OutputPath $fresh } "unsafe check name rejected: $($badCheck.Length) chars"
    }
    Assert-Throws { New-OkuFlowTestReceipt -SourceCommit $commit -Files @($testerMsi) -Check 'X' -Result Passed -OutputPath $installReceipt } 'existing receipt is never overwritten'
    Assert-Throws { New-OkuFlowTestReceipt -SourceCommit $commit -Files @($testerMsi) -Check 'X' -Result Passed -OutputPath (Join-Path $inbox 'r.txt') } 'non-json output rejected'
    Assert-Throws { New-OkuFlowTestReceipt -SourceCommit $commit -Files @($testerMsi) -Check 'X' -Result Passed -OutputPath (Join-Path $work 'nope/r.json') } 'missing output directory rejected'
    Assert-True (![IO.File]::Exists($fresh)) 'rejected inputs write no receipt'
    Assert-Throws { Get-OkuFlowTestSummary -SourceCommit $commit -Files @('relative.msi') } 'summary requires absolute asset paths'
    Assert-Throws { Get-OkuFlowTestSummary -SourceCommit 'HEAD' -Files $release } 'summary requires a full commit'

    # --- Receipt bytes are deterministic across runs.
    $again = Join-Path $inbox 'install-again.json'
    New-OkuFlowTestReceipt -SourceCommit $commit -Files @($testerMsi) -Check 'MSI install and launch' -Result Passed -OutputPath $again | Out-Null
    Assert-True ([IO.File]::ReadAllText($again) -ceq $raw) 'identical inputs produce identical receipts'
    $order1 = Join-Path $inbox 'order1.json'; $order2 = Join-Path $inbox 'order2.json'
    New-OkuFlowTestReceipt -SourceCommit $commit -Files @($testerZip, $testerMsi) -Check 'Pair' -Result Passed -OutputPath $order1 | Out-Null
    New-OkuFlowTestReceipt -SourceCommit $commit -Files @($testerMsi, $testerZip) -Check 'Pair' -Result Passed -OutputPath $order2 | Out-Null
    Assert-True ([IO.File]::ReadAllText($order1) -ceq [IO.File]::ReadAllText($order2)) 'asset order does not change receipt bytes'

    Write-Output "PASS: $assertions release-evidence assertions (tested/untested, skipped, missing, same-name different bytes, commit mismatch, $($cases.Count) tamper/malformed cases, JSON safety)."
} finally {
    if ([IO.Directory]::Exists($work)) { Remove-Item -LiteralPath $work -Recurse -Force }
}
