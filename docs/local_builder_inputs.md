# Build the Windows package from Linux

The host runs Git, Python and the GitHub publisher. A local Windows x64 guest
runs MSVC, CUDA, LLVM, Qt and WiX. It can use a software display and needs no
GPU passthrough, CUDA driver, Visual Studio installation, nested Windows
Sandbox, GitHub login or connection to another PC. Keep the guest private.
Allow room for the kit, application, snapshot, extracted MSI and archives.
The initial Windows 11 setup used a 6 GiB guest with about 30 GiB free.

## Build with an existing kit

Start your local guest and check that its SSH alias runs commands through
Windows OpenSSH with the default cmd.exe shell. It needs Windows tar and
write access for a temporary directory on the system drive. Use a clean
checkout. Choose a new release version and output directory.

```bash
python3 -B tools/windows/build_local.py --guest build-vm \
  --kit .build/windows-kit/kit.tgz --version "$VERSION" \
  --output ".release/$VERSION" --allow-unsigned-preview
```

Keep `kit.tgz.sha256` beside the archive. The host verifies the kit and
sends it and one commit with its trees and blobs. The guest
gets no host Git configuration, remote URL, credentials or local work files.
The build uses two jobs by default. The host checks the source, target list,
signing mode, sizes and SHA-256 hashes before removing its unique guest
directory. If interrupted, inspect the printed directory and any remaining
processes before removing just that directory. A failed transfer leaves
partial output for diagnosis. Use a fresh output folder on retry.

The example explicitly creates an unsigned preview. For a signed build,
omit the flag and configure a trusted signing identity inside the guest.
Never include a key in the kit. Follow the
[GitHub publishing steps](windows_distribution.md#automated-build-package-and-publication)
on the host. Upload only the MSI, portable ZIP and checksum file.

## Prepare a new private kit

Use Python 3.14, curl, 7-Zip, GNU tar, gzip and uv on Linux. Install Qt in a
fresh private cache. Obtain the Microsoft, NVIDIA, Qt and other SDKs under
their respective terms. Never redistribute this development archive.
The application carries its own reviewed runtime inventory and notices.

```bash
set -eu
root="$PWD/.build/windows-kit"
mkdir -p "$root"
uv venv --python 3.12 "$root/venv"
uv pip install --python "$root/venv/bin/python" \
  'git+https://github.com/miurahr/aqtinstall.git@076e1659807d0b362a3ed684d54c2e9c775eb9c7'
"$root/venv/bin/aqt" install-qt windows desktop 6.12.0 win64_msvc2022_64 \
  --modules qtmultimedia qtspeech qtimageformats -O "$root/qt"
"$root/venv/bin/aqt" install-src windows desktop 6.12.0 \
  --archives qtmultimedia -O "$root/qt"
zip="$root/OkuFlow-0.4.5-windows-x64.zip"
curl -fL --retry 3 -o "$zip" \
  https://github.com/okuflow/okuflow-public/releases/download/v0.4.5/OkuFlow-0.4.5-windows-x64.zip
echo "52c921856fd139bba76b58eac5a421f4fc1220f98a5012383c3e37fdc9b1ad76  $zip" | sha256sum -c -
python3 -B tools/windows/prepare_kit.py "$root" "$zip"
```

The [kit pins](../tools/windows/kit.json) select MSVC 14.52 x64, the Windows
10.0.26100 SDK, CUDA 13.4.92, TensorRT headers, Vulkan headers and shader tools,
ONNX Runtime and ncnn development files, Qt PDF, Git, PowerShell, Python,
CMake, Ninja, WiX and .NET. The [LLVM helper](../tools/amd/windows_llvm.py)
supplies the AMD compiler, linker and disassembler. The guest checks the
compiler, linker and dumpbin paths and digests in its process-local environment.
No toolchain or driver is installed system-wide.

The seed ZIP is a convenient source of **unchanged dependencies**. Each
selected runtime, notice, model, qpdf file and reviewed source-built adb
component must match its own repository pin. No OkuFlow application, launcher,
MCP executable or compiled application kernel is reused. When dependencies
change, prepare the new inputs from the [OCR](uct_distribution.md),
[AMD](uct_amd.md#build) and [adb](adb_distribution.md) recipes and update
the matching pins and kit. A mismatch stops preparation. Keep a verified
kit locally for offline builds.

For a Windows-only builder, unpack the kit with `sdk` and `6.12.0` side by
side. From a clean checkout run the following in PowerShell.

```powershell
& "$kit/sdk/ps/pwsh.exe" -NoProfile -File scripts/build_windows_release.ps1 `
    -KitRoot $kit -Version $version -AllowUnsignedPreview
```

Omit `-KitRoot` on a provisioned machine with the registered Visual Studio
toolchain and the complete SDK and payload paths already configured.
