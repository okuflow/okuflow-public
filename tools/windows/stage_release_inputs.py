"""Recover only pinned redistributable inputs from an existing OkuFlow ZIP."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import uuid
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]


def stage(archive: Path, destination: Path) -> None:
    def pin(relative):
        return json.loads((ROOT / "scripts" / relative).read_text(encoding="utf-8-sig"))

    def extract(member: str, out: str, digest: str) -> Path:
        relative = PurePosixPath(out)
        if relative.is_absolute() or ".." in relative.parts or any(c in out for c in ":\\"):
            raise ValueError("Unsafe input path")
        target = destination / relative
        if not target.resolve().is_relative_to(destination.resolve()):
            raise ValueError(f"Path leaves input directory: {out}")
        h = sha256()
        if target.exists():
            with target.open("rb") as existing:
                for block in iter(lambda: existing.read(1 << 20), b""):
                    h.update(block)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(uuid.uuid4().hex + ".partial")
            try:
                with tmp.open("xb") as dst, package.open(member) as src:
                    for block in iter(lambda: src.read(1 << 20), b""):
                        dst.write(block)
                        h.update(block)
                if h.hexdigest() == digest.lower():
                    tmp.rename(target)
            finally:
                tmp.unlink(missing_ok=True)
        if h.hexdigest() != digest.lower():
            raise ValueError(f"Payload pin mismatch: {out}")
        return target

    with ZipFile(archive) as package:
        for entry in pin("uct/distribution.json")["files"]:
            if entry["root"] != "repo":
                extract(entry["path"], entry["root"] + "/" + entry["source"], entry["sha256"])
        adb = pin("adb-source/distribution.json")
        name = "platform-tools/adb-build.json"
        manifest = extract("app/" + name, "adb/" + name, adb["manifestSha256"])
        for entry in json.loads(manifest.read_text(encoding="utf-8-sig"))["files"]:
            name = entry["path"]
            extract("app/" + name, "adb/" + name, entry["sha256"])
        qpdf = pin("qpdf/pins.json")
        for entry in qpdf["files"] + qpdf["notices"]:
            name = entry["path"]
            extract("app/qpdf/" + name, "qpdf/" + name, entry["sha256"])
        crt = pin("vc-runtime/pins.json")["installer"]
        extract("app/" + crt["name"], "redist/" + crt["name"], crt["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    stage(args.archive, args.destination)
