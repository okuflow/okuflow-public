"""Build in an already reserved local Windows VM. No Git remote or GitHub token enters it."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[2]
TARGETS = ROOT / "scripts/windows-installer/release_targets.json"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def clean_head():
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("Commit or set aside source changes before packaging")
    return git("rev-parse", "HEAD")


def pack_source(commit, path):
    # A shallow checkout with one commit, its tree and blobs. Never copy
    # .git/config, credential helpers, work directories, or untracked files.
    objects = [commit, git("rev-parse", commit + "^{tree}"),
               git("ls-tree", "--format=%(objectname)", "-rt", commit)]
    with path.open("xb") as dest:
        subprocess.run(["git", "pack-objects", "--stdout", "--threads=2"], cwd=ROOT,
                       input=("\n".join(objects) + "\n").encode(), stdout=dest, check=True)


def filenames(version):
    return [f"OkuFlow-{version}-x64.msi", f"OkuFlow-{version}-windows-x64.zip", "SHA256SUMS.txt"]


def verify(directory, commit, version, preview):
    build = json.loads((directory / "build.json").read_bytes())
    if (build["schema"] != "okuflow.windows-build.v1" or build["sourceCommit"] != commit
            or build["version"] != version or build["unsignedPreview"] is not preview
            or build["targets"] != json.loads(TARGETS.read_bytes())):
        raise ValueError("VM built a different source, version, signing mode or target set")
    names = filenames(version)
    if [entry["name"] for entry in build["files"]] != names:
        raise ValueError("Unexpected release assets")
    for entry in build["files"]:
        path = directory / entry["name"]
        with path.open("rb") as src:
            digest = hashlib.file_digest(src, "sha256").hexdigest()
        if entry["bytes"] != path.stat().st_size or entry["sha256"] != digest:
            raise ValueError(f"Transfer verification failed for {path}")
    checksums = [f"{entry['sha256']} *{entry['name']}" for entry in build["files"][:2]]
    if (directory / names[2]).read_text().splitlines() != checksums:
        raise ValueError("Downloaded checksum list does not match the packages")


def check_kit(kit):
    # Creation and upload can be months apart. Catch truncated or stale
    # archives before sending several GiB to the guest.
    digest, name = kit.with_name(kit.name + ".sha256").read_text().strip().split(maxsplit=1)
    with kit.open("rb") as src:
        if name != kit.name or hashlib.file_digest(src, "sha256").hexdigest() != digest:
            raise ValueError("The private SDK archive does not match its checksum")


def collect(guest, output, directory, commit, version, preview):
    for name in ["build.json", *filenames(version)]:
        subprocess.run(["scp", "-B", f"{guest}:{output}/{name}", directory / name], check=True)
    verify(directory, commit, version, preview)


def build(guest, kit, directory, version, preview, jobs):
    # Only a simple OpenSSH alias and integers cross the cmd.exe boundary.
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", guest) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Use an SSH host alias and a numeric major.minor.patch version")
    if not 1 <= jobs <= 64 or not kit.is_file():
        raise ValueError("Pass a prepared private kit archive and a job count between 1 and 64")
    commit = clean_head()
    check_kit(kit)
    run = "C:/OkuFlow-" + uuid.uuid4().hex[:12]
    windows = run.replace("/", "\\")
    directory.mkdir(parents=True, exist_ok=False)

    def ssh(command):
        subprocess.run(["ssh", "-o", "BatchMode=yes", guest, command], check=True)

    def upload(path, name):
        subprocess.run(["scp", "-B", path.resolve(), f"{guest}:{run}/{name}"], check=True)

    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        pack = Path(scratch) / "source.pack"
        pack_source(commit, pack)
        ssh(f"mkdir {windows}")
        print("Private VM staging directory", windows, flush=True)
        upload(pack, "source.pack")
        upload(kit, "kit.tgz")
        ssh(f"cd /d {windows} && tar -xzf kit.tgz && del kit.tgz")
        ssh(fr'cd /d {windows} && set "PATH={windows}\sdk\git\cmd;%PATH%" && '
            fr'git init -q src && cd src && git index-pack --stdin <..\source.pack && '
            fr'(echo {commit})>.git\shallow && git -c core.autocrlf=false checkout -q --detach {commit}')
        ssh(fr'cd /d {windows}\src && ..\sdk\ps\pwsh.exe -NoProfile -NonInteractive '
            fr'-File scripts\build_windows_release.ps1 -KitRoot {windows} -Version {version} '
            fr'-OutputDirectory {windows}\out -Jobs {jobs}' + (" -AllowUnsignedPreview" if preview else ""))
        collect(guest, run + "/out", directory, commit, version, preview)
        ssh(f"rmdir /s /q {windows}")
    print("Verified packages from", commit, "in", directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guest", required=True, help="SSH alias of the reserved Windows VM")
    parser.add_argument("--kit", type=Path, required=True, help="Private archive from prepare_kit.py")
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory outside tracked source")
    parser.add_argument("--allow-unsigned-preview", action="store_true")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    build(args.guest, args.kit, args.output.resolve(), args.version, args.allow_unsigned_preview, args.jobs)
