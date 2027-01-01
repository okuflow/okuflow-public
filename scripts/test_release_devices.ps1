#Requires -Version 7.0
# Test the actual CTest skip representation without graphics hardware.
param([Parameter(Mandatory)][string]$CTest)
$ErrorActionPreference = 'Stop'
$runner = Join-Path $PSScriptRoot 'run_test_gate.ps1'
$errors = $null
$ast = [Management.Automation.Language.Parser]::ParseFile($runner, [ref]$null, [ref]$errors)
if ($errors.Count) { throw "Gate parse errors: $errors" }
foreach ($definition in $ast.FindAll({param($node) $node -is [Management.Automation.Language.FunctionDefinitionAst]}, $false)) {
    . ([scriptblock]::Create($definition.Extent.Text))
}
$work = Join-Path ([IO.Path]::GetTempPath()) "okuflow-release-devices-$([guid]::NewGuid())"
New-Item -ItemType Directory -Path $work | Out-Null
try {
    $pwsh = [Environment]::ProcessPath.Replace('\','/')
    @"
add_test(no_device "$pwsh" "-NoProfile" "-Command" "exit 77")
set_tests_properties(no_device PROPERTIES SKIP_RETURN_CODE 77)
add_test(disabled "$pwsh" "-NoProfile" "-Command" "exit 0")
set_tests_properties(disabled PROPERTIES DISABLED TRUE)
add_test(regex "$pwsh" "-NoProfile" "-Command" "Write-Host missing")
set_tests_properties(regex PROPERTIES SKIP_REGULAR_EXPRESSION "missing")
"@ | Set-Content (Join-Path $work 'CTestTestfile.cmake') -Encoding utf8NoBOM
    $xml = Join-Path $work 'cases.xml'
    & $CTest --test-dir $work --output-junit $xml
    if ($LASTEXITCODE) { throw 'Synthetic CTest run failed.' }
    $cases = ([xml](Get-Content $xml -Raw)).testsuite.testcase
    if ($cases.Count -ne 3) { throw 'Expected three CTest records.' }
    foreach ($case in $cases) {
        if ((Get-CaseResult $case) -ne 'Skipped' -or (Test-DeviceUnavailable $case) -ne ($case.name -eq 'no_device')) {
            throw "Incorrect CTest skip handling for $($case.name)"
        }
    }
} finally {
    Remove-Item -LiteralPath $work -Force -Recurse
}

$release = Get-CapabilityRequirements 'windows-release'
$strict = Get-CapabilityRequirements 'windows-cuda'
$inventory = @($release.tests | ForEach-Object { @{name=$_;properties=@()} })
$inventory += @{name='native';properties=@(@{name='LABELS';value=@('gui')})}
$records = @{}
foreach ($test in $inventory) { $records[$test.name] = @{status='Passed'} }
foreach ($profile in @($strict,$release)) {
    if ((Get-CapabilityVerdict $profile $inventory $records @($inventory.name)).state -ne 'Passed') {
        throw 'Fully executed hardware tests must pass.'
    }
}
foreach ($name in $release.deviceTests) { $records[$name] = @{status='Skipped';deviceUnavailable=$true} }
$result = Get-CapabilityVerdict $release $inventory $records @($inventory.name)
if ($result.state -ne 'Passed' -or @($result.cases | Where-Object state -CEQ 'Unavailable').Count -ne 14 -or
    $records.maxine_async_cuda.status -ne 'Skipped') { throw 'The release should preserve each unavailable device result.' }
if ((Get-CapabilityVerdict $strict $inventory $records @($inventory.name)).state -ne 'Blocked') {
    throw 'The strict NVIDIA test profile accepted unavailable hardware.'
}
foreach ($name in @('native','cuda_architecture_coverage','uct_amd_verify-objects','recording_manager','portable_compute','maxine_async_cuda')) {
    $old = $records[$name]
    foreach ($status in @('Skipped','Failed','PassedWithSkips','Unfinished','Interrupted')) {
        $records[$name] = @{status=$status; deviceUnavailable=($name -ne 'maxine_async_cuda')}
        if ((Get-CapabilityVerdict $release $inventory $records @($inventory.name)).state -notin @('Blocked','Failed')) {
            throw "Incorrect release verdict for $name $status"
        }
    }
    $records[$name] = $old
}
$records.Remove('maxine_navigation_cuda')
if ((Get-CapabilityVerdict $release $inventory $records @($inventory.name)).state -ne 'Blocked') {
    throw 'Missing device test accepted.'
}
Write-Host 'PASS release checks with and without graphics hardware, including mandatory failure cases.'
