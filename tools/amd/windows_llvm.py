"""Prepare build-only LLVM 21 with the AMDGPU backend, without installing a driver.

Package pins and extraction adapted from OkuRead tools/ci/portable_inputs.py
at c8c1804ebd73afc7466d5083d99630f8dc2a863b. Requires Python 3.11+.
"""
import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

try:
    from compression.zstd import ZstdFile
except ImportError:  # Python 3.11 to 3.13
    from zstandard import open as ZstdFile


def extract(package, output, files):
    wanted = {"Library/bin/" + name for name in files}
    with ZipFile(package) as archive:
        for name in archive.namelist():
            if not name.startswith("pkg-") or not name.endswith(".tar.zst"):
                continue
            with archive.open(name) as entry, ZstdFile(entry, "rb") as reader:
                with tarfile.open(fileobj=reader, mode="r|") as bundle:
                    for member in bundle:
                        if member.isfile() and member.name in wanted:
                            target = output / Path(member.name).name
                            with bundle.extractfile(member) as source, target.open("xb") as dest:
                                shutil.copyfileobj(source, dest)
                            wanted.remove(member.name)
                            if not wanted:
                                return
    raise ValueError(f"Missing files in {package}: {sorted(wanted)}")


def prepare(work):
    # Only unpack the named tool binaries. Never run package install scripts.
    output = work / "bin"
    output.mkdir()
    for name, digest, files in (
        ("clang-21-21.1.8-default_h60d8c9f_7.conda", "d3a9beb7a4808cf705493debea3de92569feb64f2179a6b31a1653ba8f2dfb62",
         ["clang-21.exe"]),
        ("lld-21.1.8-he13e66b_2.conda", "899e1e7e86f5df2e95a9bede6f79de7e2a4465c49bc68aca9fbc6893ef36db87",
         ["ld.lld.exe"]),
        ("llvm-tools-21.1.8-he5be12e_1.conda", "de8ea17ead9506c06136d1fc36f470df95fad2d39e8681e3e8d4ad0e6e2a909c",
         ["llvm-objdump.exe"]),
        ("zstd-1.5.7-h534d264_7.conda", "ca7daae4f218a11fab82cc2857f0ea518ec3f46acec60490485347a4c22c6b3e",
         ["zstd.dll"]),
        ("libzlib-1.3.2-hfd05255_3.conda", "0629c2cc0404d3bb29d6baa7b4ba62da80797015e86de050db81ea5a07050527",
         ["zlib.dll"]),
        ("libxml2-16-2.15.4-h8bf55de_2.conda", "1af34cd664a9c51875f6abc39b8cf51131f90572f704260a0c50e9e49c3e256d",
         ["libxml2.dll"]),
        ("libiconv-1.18-hc1393d2_3.conda", "35e04e3ddac7720fc7c550a1c9f998604299d6a7bd1f3ec9b2825d825061daa2",
         ["iconv.dll", "charset.dll"]),
    ):
        print("Verifying", name, flush=True)
        package = work / name
        with urlopen("https://conda.anaconda.org/conda-forge/win-64/" + name, timeout=120) as stream:
            with package.open("xb") as dest:
                shutil.copyfileobj(stream, dest)
        with package.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {name}")
        extract(package, output, files)
        package.unlink()
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="LLVM root under the shared sdk directory")
    root = parser.parse_args().root
    root.mkdir(parents=True, exist_ok=True)
    if (root / "bin").exists():
        parser.error(f"Choose a fresh LLVM directory. Already present: {root / 'bin'}")
    with tempfile.TemporaryDirectory(dir=root) as folder:
        prepare(Path(folder)).rename(root / "bin")
    print("Prepared build tools in", root / "bin")
