"""Prepare a private, relocatable Windows x64 toolchain on Linux (Python 3.14)."""
import argparse
from compression import zstd
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from zipfile import ZipFile

from stage_release_inputs import stage

HERE = Path(__file__).resolve().parent
WINSDK = "WindowsKits/10"
VERSION = "10.0.26100.0"


def verified(cache, name, pin):
    target = cache / name
    download = not target.exists()
    path = target.with_suffix(".partial") if download else target
    if download:
        subprocess.run(["curl", "--fail", "--location", "--retry", "3", "-o", path, pin["url"]], check=True)
    with path.open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != pin["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path}")
    if download:
        path.rename(target)
    return target


def output(name, member):
    """Map only required components from verified vendor archives."""
    _, _, tail = member.partition("/")
    if name.startswith("vct-"):
        if member.startswith("Contents/VC/") and not member.endswith(".pdb"):
            return tail
    elif name.startswith("nv-"):
        if tail and tail != "LICENSE":
            return "cuda/" + tail
    elif name == "microsoft.windows.sdk.cpp.zip":
        if member.startswith((f"c/Include/{VERSION}/", f"c/bin/{VERSION}/x64/")):
            return f"{WINSDK}/{tail}"
    elif name == "microsoft.windows.sdk.cpp.x64.zip":
        if member.startswith(("c/um/x64/", "c/ucrt/x64/")):
            return f"{WINSDK}/Lib/{VERSION}/{tail}"
    elif name == "ort.zip":
        if member.startswith("build/native/include/"):
            return "ocr-deps/microsoft.ml.onnxruntime.directml.1.24.4/" + member
    elif name == "ncnnSdk.zip":
        if tail.startswith(("x64/include/", "x64/lib/")):
            return "ocr-deps/" + member
    elif name == "tensorrt.zip":
        if tail.startswith("include/"):
            return "tensorrt/" + tail
    elif name == "vulkan-headers.zip":
        if tail.startswith("include/"):
            return "Vulkan/Include/" + tail.removeprefix("include/")
    elif name.startswith("cmake-"):
        return "cmake/" + tail
    else:
        folder = {"MinGit": "git", "PowerShell": "ps", "ninja": "ninja",
                  "runtime.zip": "dotnet", "python.zip": "python"}[name.split("-")[0]]
        return f"{folder}/{member}"


def shaders(package, dest):
    dest.mkdir(parents=True, exist_ok=True)
    data = next(n for n in package.namelist() if n.startswith("pkg-"))
    with package.open(data) as stream, zstd.open(stream) as raw, tarfile.open(fileobj=raw, mode="r|") as tar:
        for item in tar:
            if item.isfile() and item.name.endswith((".dll", "/glslc.exe")):
                with (dest / Path(item.name).name).open("wb") as out:
                    shutil.copyfileobj(tar.extractfile(item), out)


def prepare(root, archive):
    cache, sdk = root / "input", root / "sdk"
    cache.mkdir(parents=True, exist_ok=True)
    stage(archive, sdk)
    for name, pin in json.loads((HERE / "kit.json").read_text()).items():
        print("Verifying", name, flush=True)
        src = verified(cache, name, pin)
        if name == "wix.zip":
            shutil.copyfile(src, sdk / "wix.5.0.2.nupkg")
        elif name == "qtpdf.7z":
            subprocess.run(["7z", "x", "-y", f"-o{root / 'qt/6.12.0/msvc2022_64'}", src], check=True)
        else:
            with ZipFile(src) as package:
                if name.endswith(".conda"):
                    shaders(package, sdk / "Vulkan/Bin")
                    continue
                for item in package.infolist():
                    if item.is_dir():
                        continue
                    path = output(name, item.filename)
                    if path:
                        target = sdk / path
                        if not target.resolve().is_relative_to(sdk.resolve()) or ":" in path or "\\" in path:
                            raise ValueError(path)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with package.open(item) as inp, target.open("wb") as out:
                            shutil.copyfileobj(inp, out)
    llvm = sdk / "llvm-21"
    if not (llvm / "bin").exists():
        subprocess.run([sys.executable, HERE.parent / "amd/windows_llvm.py", "--root", llvm], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path, help="OkuFlow ZIP with the current pinned redistributables")
    args = parser.parse_args()
    if not (args.root / "qt/6.12.0/msvc2022_64/bin/qmake.exe").is_file():
        parser.error("Install the Windows Qt SDK into <root>/qt first (docs/local_builder_inputs.md)")
    prepare(args.root, args.archive)
    bundle = args.root.resolve() / "kit.tgz"
    subprocess.run(["tar", "-I", "gzip -1", "-cf", bundle, "-C", args.root.resolve(), "sdk",
                    "-C", args.root.resolve() / "qt", "6.12.0"], check=True)
    with bundle.open("rb") as data:
        digest = hashlib.file_digest(data, "sha256").hexdigest()
    bundle.with_suffix(".tgz.sha256").write_text(f"{digest}  {bundle.name}\n")
    print("Private build kit:", bundle)
