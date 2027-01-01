#Requires -Version 7.0
# Dot-source in a fresh process. Only this process and its children use the kit.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$KitRoot, [ValidateRange(1,64)][int]$Jobs = 2)
$ErrorActionPreference = 'Stop'
if (-not $IsWindows) { throw 'Run the compiler in the Windows x64 guest.' }
$root = (Resolve-Path -LiteralPath $KitRoot).Path
$sdk = Join-Path $root 'sdk'
$vc = "$sdk\VC\Tools\MSVC\14.52.37025"
$win = "$sdk\WindowsKits\10"
$ver = '10.0.26100.0'
$qt = "$root\6.12.0\msvc2022_64"
$paths = @("$vc\bin\Hostx64\x64", "$win\bin\$ver\x64",
    "$sdk\VC\Redist\MSVC\14.52.37025\x64\Microsoft.VC145.CRT", "$qt\bin",
    "$sdk\cmake\bin", "$sdk\ninja", "$sdk\git\cmd", "$sdk\ps", "$sdk\python",
    "$sdk\dotnet", "$sdk\cuda\bin", "$sdk\Vulkan\Bin", "$sdk\llvm-21\bin")
foreach ($path in $paths) {
    if (!(Test-Path -LiteralPath $path -PathType Container)) { throw "Missing kit directory $path" }
}
$env:PATH = ($paths + $env:PATH) -join ';'
$env:OKUFLOW_LOCAL_SDK = $sdk
$env:VSINSTALLDIR = "$sdk\"
$env:VCINSTALLDIR = "$sdk\VC\"
$env:VCToolsInstallDir = "$vc\"
$env:VCToolsRedistDir = "$sdk\redist\"
$env:VSCMD_VER = '18.0'
$env:VSCMD_ARG_HOST_ARCH = $env:VSCMD_ARG_TGT_ARCH = 'x64'
$env:WindowsSdkDir = "$win\"
$env:WindowsSDKVersion = "$ver\"
$env:INCLUDE = "$vc\include;$vc\atlmfc\include;$win\Include\$ver\ucrt;$win\Include\$ver\shared;$win\Include\$ver\um;$win\Include\$ver\winrt;$win\Include\$ver\cppwinrt"
$env:LIB = "$vc\lib\x64;$vc\atlmfc\lib\x64;$win\Lib\$ver\um\x64;$win\Lib\$ver\ucrt\x64"
$env:QT_PREFIX = $qt
$env:VULKAN_SDK = "$sdk\Vulkan"
$env:CUDA_PATH = $env:OKUFLOW_CUDA_TOOLKIT_ROOT = $env:OKUFLOW_UCT_PAYLOAD_CUDA = "$sdk\cuda"
$env:NVCC_PREPEND_FLAGS = '--use-local-env'
$env:OKUFLOW_UCT_PAYLOAD_TENSORRT = $env:TENSORRT_ROOT = "$sdk\tensorrt"
$env:OKUFLOW_UCT_PAYLOAD_SDK = "$sdk\ocr-deps"
$env:OKUFLOW_UCT_PAYLOAD_RUNTIME = "$sdk\runtime"
$env:OKUFLOW_PLATFORM_TOOLS_DIR = "$sdk\adb"
$env:OKUFLOW_QPDF_ROOT = "$sdk\qpdf"
$env:DOTNET_ROOT = "$sdk\dotnet"
$env:DOTNET_ROLL_FORWARD = 'Major'
$env:DOTNET_CLI_TELEMETRY_OPTOUT = '1'
$env:CMAKE_BUILD_PARALLEL_LEVEL = "$Jobs"
$env:CUDAFLAGS = '--threads=1'
. (Join-Path $PSScriptRoot 'resolve_vs.ps1')
$null = Get-OkuFlowKitTools
