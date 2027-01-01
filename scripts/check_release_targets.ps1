#Requires -Version 7.0
param([Parameter(Mandatory)][string]$BuildDirectory, [Parameter(Mandatory)][string]$Application)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'windows-installer/release_build_facts.ps1')
$targets = Get-Content (Join-Path $PSScriptRoot 'windows-installer/release_targets.json') -Raw | ConvertFrom-Json
$facts = Get-OkuFlowReleaseBuildFacts $BuildDirectory Release $Application
$cache = Get-Content -LiteralPath (Join-Path $BuildDirectory CMakeCache.txt)
foreach ($flag in 'ENABLE_AMD','ENABLE_CUDA','ENABLE_TEXT_SR','REQUIRE_PORTABLE_GPU','UCT_REQUIRE_PADDLE_CPU','UCT_REQUIRE_TENSORRT') {
    if ("OKUFLOW_${flag}:BOOL=ON" -cnotin $cache) { throw "Shipping build lacks $flag" }
}
if ('OKUFLOW_AMD_TARGETS:STRING=' -cnotin $cache -or 'OKUFLOW_CUDA_ARCH_PROFILE:STRING=release' -cnotin $cache -or
    ($facts.cuda.architectures -join ',') -cne ($targets.cuda -join ',')) {
    throw 'A reduced or host-specific backend build cannot ship.'
}
$cuobjdump = Join-Path (Split-Path $facts.cuda.compiler) 'cuobjdump.exe'
& cmake "-DOKUFLOW_CUOBJDUMP=$cuobjdump" "-DOKUFLOW_EXECUTABLE=$Application" "-DOKUFLOW_EXPECTED_ARCHS=$($targets.cuda -join ',')" -P (Join-Path $PSScriptRoot '../tests/check_cuda_architectures.cmake')
if ($LASTEXITCODE) { throw 'CUDA code inventory failed.' }
$hip = & python -B (Join-Path $PSScriptRoot '../tools/amd/check_release.py') $Application
if ($LASTEXITCODE -or $hip -cne ($targets.hip -join ',')) { throw 'HIP code inventory failed.' }
Write-Output "Verified HIP OCR and effects kernels for $hip"
