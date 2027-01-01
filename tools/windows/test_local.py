"""Host-only tests for the VM transfer, kit pins and release inventory."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools.amd import compile as amd
from tools.windows import build_local as local
from tools.windows import stage_release_inputs


class LocalRelease(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.version = "1.2.3"
        self.commit = "a" * 40

    def test_archive_pins(self):
        pins = json.loads(Path(__file__).with_name("kit.json").read_bytes())
        for name, entry in pins.items():
            self.assertEqual(Path(name).name, name)
            self.assertRegex(entry["sha256"], "^[0-9a-f]{64}$")
            self.assertTrue(entry["url"].startswith("https://"))
        for source, key, name in [("uct/pins", "ort", "ort.zip"), ("uct/pins", "tensorrt", "tensorrt.zip"),
                                  ("uct/portable-ocr", "ncnnSdk", "ncnnSdk.zip"),
                                  ("windows-installer/tools", "wix", "wix.zip")]:
            project = json.loads((local.ROOT / "scripts" / (source + ".json")).read_bytes())[key]
            self.assertEqual(project["sha256"].lower(), pins[name]["sha256"])

    def test_kit_checksum(self):
        kit = self.root / "kit.tgz"
        kit.write_bytes(b"archive")
        (self.root / "kit.tgz.sha256").write_text(sha256(b"archive").hexdigest() + "  kit.tgz\n")
        local.check_kit(kit)
        kit.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            local.check_kit(kit)

    def test_inventory(self):
        targets = json.loads(local.TARGETS.read_bytes())
        self.assertEqual(targets["hip"], sorted(amd.MACHINES))
        path = self.root / "targets.cmake"
        path.write_text(f'include("{local.ROOT.as_posix()}/cmake/CudaTargets.cmake")\n'
                        'okuflow_select_cuda_architectures("13.4" arches release)\n'
                        'message("${arches}")\n')
        output = subprocess.check_output(["cmake", "-P", path], stderr=subprocess.STDOUT, text=True)
        self.assertEqual(targets["cuda"], output.strip().split(";"))

    def test_shallow_transfer(self):
        commit = local.git("rev-parse", "HEAD")
        pack = self.root / "source.pack"
        local.pack_source(commit, pack)
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        with pack.open("rb") as inp:
            subprocess.run(["git", "index-pack", "--stdin"], stdin=inp, cwd=self.root,
                           stdout=subprocess.PIPE, check=True)
        (self.root / ".git/shallow").write_text(commit + "\n")
        subprocess.run(["git", "fsck", "--no-reflogs", commit], cwd=self.root, check=True)
        self.assertEqual(subprocess.check_output(["git", "remote"], cwd=self.root), b"")

    def test_untrusted_archive(self):
        from zipfile import ZipFile
        name = "runtime/one"
        with ZipFile(self.root / "bad.zip", "w") as z:
            z.writestr(name, b"wrong")
        repo = self.root / "scripts/uct"
        repo.mkdir(parents=True)
        with patch.object(stage_release_inputs, "ROOT", self.root):
            for source in ("safe", "../../escape", "C:/absolute", "/absolute", "..\\escape"):
                pin = dict(root="runtime", path=name, source=source, sha256="0" * 64)
                (repo / "distribution.json").write_text(json.dumps(dict(files=[pin])))
                with self.assertRaises(ValueError):
                    stage_release_inputs.stage(self.root / "bad.zip", self.root / "sdk")
        self.assertFalse((self.root / "escape").exists())
        self.assertFalse((self.root / "sdk/runtime/safe").exists())

    def test_package(self):
        entries = []
        for name in local.filenames(self.version):
            data = name.encode()
            if name.endswith(".txt"):
                data = "".join(f"{f['sha256']} *{f['name']}\r\n" for f in entries).encode()
            (self.root / name).write_bytes(data)
            entries.append(dict(name=name, bytes=len(data), sha256=sha256(data).hexdigest()))
        record = dict(schema="okuflow.windows-build.v1", version=self.version, sourceCommit=self.commit,
                      unsignedPreview=True, targets=json.loads(local.TARGETS.read_bytes()), files=entries)

        def check(**changes):
            (self.root / "build.json").write_text(json.dumps({**record, **changes}))
            local.verify(self.root, self.commit, self.version, True)

        check()
        for change in [dict(sourceCommit="b"*40), dict(unsignedPreview=False), dict(version="1.2.4"),
                       dict(targets={}), dict(files=entries[:2]), dict(files=entries+entries)]:
            with self.assertRaises(ValueError):
                check(**change)
        (self.root / entries[0]["name"]).write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            check()


if __name__ == "__main__":
    unittest.main()
