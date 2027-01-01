"""Host-only tests for the offline AMD code generator. No GPU or SDK is required."""
from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import check_release, compile as compiler
else:
    import check_release
    import compile as compiler


def fixture(target: str, *, ocr: bool = False, triple: bytes | None = None) -> bytes:
    """Synthetic headers and notes for the embedder. Never execute this fixture."""
    data = bytearray(512)
    data[:9] = b"\x7fELF\x02\x01\x01\x40\x03"
    struct.pack_into("<HHIQQQIHHHHHH", data, 16, 3, 224, 1, 0, 64, 448,
                     compiler.MACHINES[target], 64, 56, 2, 64, 1, 0)
    struct.pack_into("<IIQQQQQQ", data, 64, 1, 5, 192, 0, 0, 64, 64, 8)
    struct.pack_into("<IIQQQQQQ", data, 120, 4, 4, 256, 0, 0, 128, 128, 4)
    metadata = b"\x82\xaeamdhsa.kernels\x90\xadamdhsa.target"
    if triple is None:
        metadata += b"\xbaamdgcn-amd-amdhsa--" + target.encode("ascii")
    else:
        metadata += b"\xd9" + bytes([len(triple)]) + triple
    if ocr:
        records = bytearray()
        kernels = compiler.kernels_for(target)
        for kernel in sorted(kernels):
            symbol = (kernel + ".kd").encode("ascii")
            records += b"\x83\xa7.symbol" + bytes([0xa0 + len(symbol)]) + symbol
            records += b"\xaf.wavefront_size\x20\xb8.max_flat_workgroup_size" + (b"\xcd\x01\x00" if kernel == "image_pass" else b"\xcc\x80")
        metadata = metadata.replace(b"\x90", b"\xdc" + struct.pack(">H", len(kernels)) + records)
        data.extend(bytes(2048))
        struct.pack_into("<Q", data, 40, len(data)-64)
        struct.pack_into("<QQ", data, 120+32, 2176, 2176)
    struct.pack_into("<III8s", data, 256, 7, len(metadata), 32, b"AMDGPU\0")
    data[276:276 + len(metadata)] = metadata
    data[192:200] = b"\x01\x23\x45\x67\x89\xab\xcd\xef"
    return bytes(data)


def listing(*ops: str, kernel="generated", start=0x1000) -> str:
    """Model llvm-objdump's PC/word columns, including two-word LDS and WMMA operations."""
    lines, pc = [f"{start:016x} <{kernel}>:"], start
    for op in ops:
        words = 2 if op.startswith(("ds_", "v_wmma")) else 1
        lines.append(f"\t{op} // {pc:012X}:" + " 00000000" * words)
        pc += 4 * words
    return "\n".join(lines)


def ocr_listing(target: str, *dense: str) -> str:
    if target.startswith("gfx12"):
        sync = ("s_wait_dscnt 0x0", "s_barrier_signal -1", "s_barrier_wait 0xffff")
    else:
        sync = ("s_waitcnt lgkmcnt(0)", "s_barrier")
    other = listing("ds_store_b32", *sync, "s_endpgm")
    if target.startswith("gfx103"):
        other += "\n" + listing(DOT4, "s_endpgm", kernel="byte_product", start=0x1800)
    return other + "\n" + listing(*dense, "s_endpgm", kernel="dense_pointwise", start=0x2000)


DOT = "v_dot2c_f32_f16 v45, v52, v48"
DOT4 = "v_dot4c_i32_i8 v15, v2, v11"


def wmma(target: str) -> tuple[str, ...]:
    """Wave32 register spans from LLVM's gfx1100 and gfx1200 disassemblies."""
    if target.startswith("gfx12"):
        left, right = ("v[45:48]", "v[49:52]"), ("v[53:56]", "v[57:60]")
    else:
        left, right = ("v[50:57]", "v[58:65]"), ("v[42:49]", "v[66:73]")
    return tuple(f"v_wmma_f32_16x16x16_f16 v[{k}:{k+7}], {a}, {b}, v[{k}:{k+7}]"
                 for k, (a, b) in zip((24, 16, 8, 0), ((a, b) for b in right for a in left), strict=True))


class LdsWaits(unittest.TestCase):
    def test_native_waits_and_barriers(self):
        for target in compiler.MACHINES:
            gfx12 = target.startswith("gfx12")
            write = "ds_write2_b32" if target.startswith("gfx10") else "ds_store_b32"
            barrier = ("s_barrier_signal -1", "s_barrier_wait 0xffff") if gfx12 else ("s_barrier",)
            waits = ("s_wait_dscnt 0x0", "s_wait_loadcnt_dscnt 0x100", "s_wait_storecnt_dscnt 0") if gfx12 else (
                "s_waitcnt vmcnt(1) lgkmcnt(0)", "s_waitcnt 0", "s_waitcnt_lgkmcnt null, 0")
            for wait in waits:
                with self.subTest(target=target, wait=wait):
                    text = listing(write, wait, "s_nop 0", *barrier, "ds_load_b32", wait, *barrier, "s_endpgm")
                    self.assertEqual(compiler.check_lds(text, target), (1, 2))

    def test_lds_read_must_retire_before_reuse(self):
        for target, load, wait, barrier in (
                ("gfx1034", "ds_read2_b32", "s_waitcnt lgkmcnt(0)", ("s_barrier",)),
                ("gfx1100", "ds_load_b128", "s_waitcnt lgkmcnt(0)", ("s_barrier",)),
                ("gfx1200", "ds_load_b64", "s_wait_dscnt 0", ("s_barrier_signal -1", "s_barrier_wait 0xffff"))):
            with self.subTest(target=target):
                for tail in ((), ("s_cbranch_scc1 1", wait)):
                    with self.assertRaisesRegex(ValueError, "after load"):
                        compiler.check_lds(listing("ds_store_b32", wait, *barrier, load, *tail,
                                                   *barrier, "s_endpgm"), target)
                self.assertEqual(compiler.check_lds(listing("ds_store_b32", wait, "ds_bpermute_b32",
                                                            "ds_swizzle_b32", *barrier, "s_endpgm"), target), (1, 1))

    def test_only_complete_wait_after_last_store_counts(self):
        for target, wait, barrier in (
                ("gfx1034", "s_waitcnt lgkmcnt(1)", ("s_barrier",)),
                ("gfx1100", "s_waitcnt_depctr 0", ("s_barrier",)),
                ("gfx1150", "s_wait_dscnt 0", ("s_barrier",)),
                ("gfx1200", "s_waitcnt lgkmcnt(0)", ("s_barrier_signal -1", "s_barrier_wait 0xffff")),
                ("gfx1201", "s_wait_loadcnt_dscnt 0x101", ("s_barrier_signal -1", "s_barrier_wait 0xffff"))):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "after store at 0x1008"):
                compiler.check_lds(listing("s_waitcnt lgkmcnt(0)", "s_wait_dscnt 0", "ds_store_b32",
                                           wait, *barrier, "s_endpgm"), target)

    def test_skipped_wait_and_dirty_backedge(self):
        for text in (
                listing("ds_write_b128", "s_cbranch_execz\t1", "s_waitcnt lgkmcnt(0)", "s_barrier", "s_endpgm"),
                listing("s_barrier", "ds_write_b32", "s_cbranch_scc1 65532", "s_endpgm")):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "without completed LDS wait"):
                compiler.check_lds(text, "gfx1034")
        safe = listing("s_barrier", "ds_write_b32", "s_waitcnt lgkmcnt(0)", "s_cbranch_scc1 65531", "s_endpgm")
        self.assertEqual(compiler.check_lds(safe, "gfx1034"), (1, 1))

    def test_split_barrier_must_finish_and_wait_before_signal(self):
        for ops in (("s_barrier_signal -1", "s_wait_dscnt 0", "s_barrier_wait 0xffff"),
                    ("s_wait_dscnt 0", "s_barrier_signal -1"),
                    ("s_wait_dscnt 0", "s_barrier_wait 0xffff"),
                    ("s_wait_dscnt 0", "s_barrier")):
            with self.subTest(ops=ops), self.assertRaises(ValueError):
                compiler.check_lds(listing("ds_store_b32", *ops, "s_endpgm"), "gfx1201")

    def test_missing_or_unverifiable_instructions_fail(self):
        valid = listing("ds_store_b32", "s_waitcnt lgkmcnt(0)", "s_barrier")
        for text in ("", listing("s_endpgm"), valid, valid + "\nmalformed", valid + "\n" + listing("s_endpgm"),
                     listing("ds_store_b32", "s_waitcnt lgkmcnt(0)", "s_barrier", "s_branch 87"),
                     listing("ds_store_b32", "s_waitcnt lgkmcnt(0)", "s_barrier", "s_setpc_b64 s[2:3]")):
            with self.subTest(text=text), self.assertRaises(ValueError):
                compiler.check_lds(text, "gfx1100")


class DensePointwise(unittest.TestCase):
    def test_linked_kernel_contract(self):
        source = (compiler.ROOT / "src/amd/network.cpp").read_text(encoding="utf-8")
        names = set(re.findall(r'\.kernel\("([a-z_0-9]+)"\)', source))
        # OkuFlow only asks for the best class, and has no execution probe.
        unused = {"image_pass", "verify_execution", "classifier", "softmax"}
        self.assertEqual(names, (compiler.OCR_KERNELS | compiler.RDNA2_KERNELS) - unused)
        for target in ("gfx1034", "gfx1100", "gfx1201"):
            image = fixture(target, ocr=True)
            compiler.validate(image, target, ocr=True)
            for key, replacement in ((b"scale.kd", b"other.kd"), (b".wavefront_size\x20", b".wavefront_size\x40"),
                                     (b".max_flat_workgroup_size\xcc\x80", b".max_flat_workgroup_size\xcc\x40")):
                with self.subTest(target=target, key=key), self.assertRaises(ValueError):
                    compiler.validate(image.replace(key, replacement, 1), target, ocr=True)

    def test_bit_casts_never_name_a_vector_element(self):
        # Clang 21 lowers this to the first component and gives no warning.
        element = re.compile(r"bit_cast\s*(?:<[^>]*>\s*\(|\([^,()]+,)\s*[A-Za-z_]\w*\.[xyzwrgba]\b")
        for bad in ("__builtin_bit_cast(int, a.y)", "bit_cast<int>(a.y)"):
            self.assertRegex(bad, element)
        self.assertNotRegex("__builtin_bit_cast(int, origin)", element)
        source = (compiler.ROOT / "src/amd/kernels.cpp").read_text(encoding="utf-8")
        self.assertIsNone(element.search(source))

    def test_signed_byte_projection_only_on_rdna2(self):
        image = fixture("gfx1034", ocr=True)
        for name in sorted(compiler.RDNA2_KERNELS):
            with self.subTest(name=name), self.assertRaises(ValueError):
                compiler.validate(image.replace(name.encode()+b".kd", b"z"*len(name)+b".kd"), "gfx1034", ocr=True)
        source = ocr_listing("gfx1034", DOT)
        for bad in (DOT, "s_endpgm", DOT4.replace("i32_i8", "u32_u8")):
            with self.subTest(instruction=bad), self.assertRaisesRegex(ValueError, "signed DOT4"):
                compiler.check_lds(source.replace(DOT4, bad), "gfx1034", require_dense=True)
        extra = listing(DOT4, "s_endpgm", kernel="byte_product", start=0x3000)
        with self.assertRaisesRegex(ValueError, "unexpected RDNA 2"):
            compiler.check_lds(ocr_listing("gfx1100", *wmma("gfx1100"))+"\n"+extra, "gfx1100", require_dense=True)

    def check(self, target, *ops):
        return compiler.check_lds(ocr_listing(target, *ops), target, require_dense=True)

    def test_each_target_accepts_its_native_path_and_rejects_the_other(self):
        for target in compiler.MACHINES:
            with self.subTest(target=target):
                rdna2 = target.startswith("gfx103")
                valid, wrong = ((DOT,), wmma(target)) if rdna2 else (wmma(target), (DOT,))
                self.assertEqual(self.check(target, *valid), (1, 1))
                with self.assertRaisesRegex(ValueError, f"{target}.*WMMA"):
                    self.check(target, *wrong)

    def test_missing_and_duplicate_dense_symbols_fail_only_for_production_check(self):
        text = ocr_listing("gfx1100", *wmma("gfx1100"))
        wrong = text.replace("<dense_pointwise>", "<dense_pointwise_other>")
        duplicate = text + "\n" + listing("s_endpgm", kernel="dense_pointwise", start=0x3000)
        for invalid in (wrong, duplicate):
            with self.subTest(invalid=invalid):
                self.assertEqual(compiler.check_lds(invalid, "gfx1100"), (1, 1))
                with self.assertRaisesRegex(ValueError, "one dense_pointwise"):
                    compiler.check_lds(invalid, "gfx1100", require_dense=True)

    def test_only_reachable_instructions_of_dense_pointwise_count(self):
        ops = wmma("gfx1100")
        for unreachable in (("s_branch 8", *ops), ("s_endpgm", *ops), (DOT,)):
            text = ocr_listing("gfx1100", *unreachable)
            text += "\n" + listing(*ops, "s_endpgm", kernel="pointwise", start=0x3000)
            with self.subTest(ops=unreachable), self.assertRaisesRegex(ValueError, "found 0"):
                compiler.check_lds(text, "gfx1100", require_dense=True)
        with self.assertRaisesRegex(ValueError, "found 1"):
            self.check("gfx1100", ops[0], "s_cbranch_scc1 65533")
        with self.assertRaisesRegex(ValueError, "found 3"):
            self.check("gfx1100", *ops[:3])
        self.assertEqual(self.check("gfx1100", *ops, *ops), (1, 1))

    def test_wrong_precision_tile_or_fragment_width_is_rejected(self):
        for target, other in (("gfx1102", "gfx1200"), ("gfx1153", "gfx1201"), ("gfx1201", "gfx1152")):
            valid = wmma(target)
            for invalid in (wmma(other)[0], valid[0].replace("_f32_", "_f16_"),
                            valid[0].replace("_f16 ", "_bf16 "), valid[0].replace("16x16x16", "32x16x16"),
                            valid[0].replace("24:31", "24:27"), valid[0].split()[0], valid[0] + ", v0"):
                with self.subTest(target=target, op=invalid), self.assertRaisesRegex(ValueError, "unexpected WMMA"):
                    self.check(target, invalid, *valid)

    def test_objdump_word_count_and_comment_handling(self):
        text = ocr_listing("gfx1200", *wmma("gfx1200"))
        # Real llvm-objdump sometimes puts the encoding delimiter against the final operand.
        first = "v[24:31] // 000000002000: 00000000 00000000"
        actual = "v[24:31]// 000000002000: CC404018 1C626B2D"
        self.assertIn(first, text)
        self.assertEqual(compiler.check_lds(text.replace(first, actual), "gfx1200", require_dense=True), (1, 1))
        for bad in ("v[24:31] // 000000002000: CC404018", actual.replace("1C626B2D", "ZZZZZZZZ")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compiler.check_lds(text.replace(first, bad), "gfx1200", require_dense=True)
        comment = ocr_listing("gfx1100", "s_nop 0").replace("00000000\n", "00000000 <v_wmma_f32_16x16x16_f16>\n")
        with self.assertRaisesRegex(ValueError, "found 0"):
            compiler.check_lds(comment, "gfx1100", require_dense=True)

    def test_rdna2_forbids_wmma_in_other_kernels_and_dead_code(self):
        text = ocr_listing("gfx1034", DOT)
        for extra in (listing(*wmma("gfx1100"), "s_endpgm", kernel="pointwise", start=0x3000),
                      listing("s_endpgm", *wmma("gfx1100"), kernel="other", start=0x3000)):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "unexpected WMMA"):
                compiler.check_lds(text + "\n" + extra, "gfx1034", require_dense=True)
        with self.assertRaisesRegex(ValueError, "lacks a reachable FP16 dot"):
            self.check("gfx1034", "s_endpgm", DOT)


class EmbeddedRelease(unittest.TestCase):
    def test_embedded_targets(self):
        objects = [fixture(t, ocr=True) for t in compiler.MACHINES]
        image = b"MZ" + b"padding".join(objects)
        self.assertEqual(check_release.verify(image), sorted(compiler.MACHINES))
        for bad in (image[:-1], image + objects[0], b"".join(objects[1:]),
                    fixture("gfx1030") + b"".join(objects[1:])):
            with self.assertRaises(ValueError):
                check_release.verify(bad)


class Targets(unittest.TestCase):
    def test_metadata_string_boundaries(self):
        for n, header in ((0, b"\xa0"), (31, b"\xbf"), (32, b"\xd9\x20"), (255, b"\xd9\xff")):
            self.assertEqual(compiler.metadata_string(b"x"*n), header + b"x"*n)
        with self.assertRaises(ValueError):
            compiler.metadata_string(b"x"*256)

    def test_defaults_match_runtime_and_span_rdna_families(self):
        source = (compiler.ROOT / "src/amd/hip_runtime.cpp").read_text(encoding="utf-8")
        entries = re.findall(r'\{\s*"(gfx\d+)"\s*,\s*(0x[0-9a-fA-F]+)\s*\}', source)
        self.assertEqual([(name, int(value, 16)) for name, value in entries], list(compiler.MACHINES.items()))
        expected = [f"gfx{prefix}{i}" for prefix, n in ((103, 7), (110, 4), (115, 4), (120, 2))
                    for i in range(n)]
        self.assertEqual(compiler.select_targets(None), expected)
        self.assertEqual(len(set(compiler.MACHINES.values())), len(expected))
        for name in expected:
            compiler.validate(fixture(name), name)

    def test_target_selection_is_exact_and_deterministic(self):
        self.assertEqual(compiler.select_targets(["gfx1201;gfx1034", "gfx1102,gfx1151"]),
                         ["gfx1034", "gfx1102", "gfx1151", "gfx1201"])
        for args in ([], [""], ["gfx"], ["gfx1034;"], ["gfx1034", "gfx1034"],
                     ["gfx900"], ["gfx1100:other"], ["gfx1100,../invalid"]):
            with self.subTest(args=args), self.assertRaises(ValueError):
                compiler.select_targets(args)

    def test_rejects_wrong_architecture_even_with_matching_flags(self):
        image = fixture("gfx1034")
        with self.assertRaisesRegex(ValueError, "ISA"):
            compiler.validate(image, "gfx1035")
        with self.assertRaisesRegex(ValueError, "metadata"):
            compiler.validate(image.replace(b"gfx1034", b"gfx1035"), "gfx1034")

    def test_subarchitecture_and_processor_must_both_match(self):
        for target, subarch in (("gfx1034", "10.34"), ("gfx1101", "11.01"),
                                ("gfx1150", "11.50"), ("gfx1200", "12.00")):
            with self.subTest(target=target):
                triple = f"amdgpu{subarch}-amd-amdhsa-unknown-{target}".encode("ascii")
                image = fixture(target, ocr=True, triple=triple)
                compiler.validate(image, target, ocr=True)
                for wrong in (subarch.encode("ascii"), target.encode("ascii"), b"amdhsa-unknown", b"\xd9&"):
                    with self.assertRaisesRegex(ValueError, "metadata"):
                        compiler.validate(image.replace(wrong, b"_" * len(wrong)), target, ocr=True)
        duplicate = bytearray(fixture("gfx1034", ocr=True))
        extra = b"\xadamdhsa.target\xbaamdgcn-amd-amdhsa--gfx1035"
        length, = struct.unpack_from("<I", duplicate, 260)
        duplicate[276] = 0x83
        duplicate[276 + length:276 + length + len(extra)] = extra
        struct.pack_into("<I", duplicate, 260, length + len(extra))
        with self.assertRaisesRegex(ValueError, "metadata"):
            compiler.validate(duplicate, "gfx1034", ocr=True)

    def test_rejects_invalid_elf_and_truncated_notes(self):
        image = fixture("gfx1034")
        for length in (0, 8, 63, 64, 256, len(image) - 1):
            with self.subTest(length=length), self.assertRaises(ValueError):
                compiler.validate(image[:length], "gfx1034")
        for offset in (0, 4, 5, 7, 8, 16, 18, 20, 33, 40, 49, 52, 54, 57, 58, 60, 68, 153, 261, 264, 268):
            broken = bytearray(image)
            broken[offset] ^= 1
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                compiler.validate(broken, "gfx1034")


class Build(unittest.TestCase):
    def setUp(self):
        work = Path(os.environ.get("OKUFLOW_WORK_DIR", compiler.ROOT / ".work")) / "amd-compiler-tests"
        work.mkdir(parents=True, exist_ok=True)
        scratch = tempfile.TemporaryDirectory(dir=work)
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.source = self.root / "source file.cpp"
        self.source.write_text("// generated\n", encoding="utf-8")
        self.abi = self.root / "kernel_abi.hpp"
        self.abi.write_bytes(b"// first\n")
        self.padding = self.root / "padding.hpp"
        self.padding.write_bytes(b"// first\n")
        self.output = self.root / "generated" / "objects.cpp"

    def build(self, objdump=None):
        with contextlib.redirect_stdout(io.StringIO()):
            compiler.build(self.source, self.output, "my clang", "my lld", ["gfx1034", "gfx1100"], objdump)

    def test_build_commands_and_byte_order(self):
        def tool(command, *, env, check):
            self.assertTrue(check)
            path = Path(command[-1])
            self.assertEqual(path.parent.parent, self.output.parent.absolute())
            for key in ("TEMP", "TMP", "TMPDIR"):
                self.assertEqual(Path(env[key]), path.parent)
            if command[0] == "my clang":
                self.assertIn(f"-mcpu={path.stem}", command)
                for option in ("-mcode-object-version=5", "-mno-wavefrontsize64", "-nogpulib",
                               "--target=amdgcn-amd-amdhsa", self.source.absolute()):
                    self.assertIn(option, command)
                path.write_bytes(b"object")
            else:
                self.assertEqual(command[0], "my lld")
                self.assertIn("--no-undefined", command)
                self.assertIn(path.with_suffix(".o"), command)
                path.write_bytes(fixture(path.stem))

        with patch.object(subprocess, "run", side_effect=tool) as run:
            self.build()
            self.assertEqual(run.call_count, 4)
            text = self.output.read_text(encoding="ascii")
            self.assertIn('names[] = {"gfx1034", "gfx1100"}', text)
            self.assertNotIn("gfx1035", text)
            self.assertNotIn(str(self.root), text)
            words = re.findall(r"0x([0-9a-f]+)ull", text)
            raw = b"".join(int(word, 16).to_bytes(8, "little") for word in words)
            self.assertEqual(raw, fixture("gfx1034") + fixture("gfx1100"))
            os.utime(self.output, (1000000000, 1000000000))
            stamp = self.output.stat().st_mtime_ns
            self.build()
            self.assertEqual(self.output.stat().st_mtime_ns, stamp)
        self.assertEqual(list(self.output.parent.iterdir()), [self.output])

    def test_failure_keeps_existing_translation_unit(self):
        self.output.parent.mkdir()
        self.output.write_bytes(b"previous")
        for failure in (ValueError("bad target"), subprocess.CalledProcessError(1, "clang"), b"bad ELF"):
            with (self.subTest(failure=failure),
                  patch.object(compiler, "compile_one", side_effect=[fixture("gfx1034"), failure]),
                  self.assertRaises((ValueError, subprocess.CalledProcessError))):
                self.build()
            self.assertEqual(self.output.read_bytes(), b"previous")
            self.assertEqual(list(self.output.parent.iterdir()), [self.output])

    def test_optional_check_runs_on_every_target_before_replacing_output(self):
        self.output.parent.mkdir()
        self.output.write_bytes(b"previous")
        seen = []

        def objdump(command, *, env, check, **kwargs):
            path = Path(command[-1])
            self.assertEqual(command, ["LLVM objdump", "-d", f"--mcpu={path.stem}", path])
            self.assertEqual(path.suffix, ".hsaco")
            self.assertEqual(Path(env["TEMP"]), path.parent)
            self.assertTrue(check)
            seen.append(path.stem)
            text = ocr_listing(path.stem, DOT)
            if path.stem == "gfx1100":
                text = text.replace("s_waitcnt lgkmcnt(0)", "s_nop 0")
            return subprocess.CompletedProcess(command, 0, text)

        with (patch.object(compiler, "compile_one", side_effect=[fixture("gfx1034"), fixture("gfx1100")]),
              patch.object(subprocess, "run", side_effect=objdump),
              self.assertRaisesRegex(ValueError, "gfx1100 generated.*without completed LDS wait")):
            self.build("LLVM objdump")
        self.assertEqual(seen, ["gfx1034", "gfx1100"])
        self.assertEqual(self.output.read_bytes(), b"previous")
        self.assertEqual(list(self.output.parent.iterdir()), [self.output])

    def test_unexpected_dense_isa_does_not_replace_previous_translation_unit(self):
        self.output.parent.mkdir()
        self.output.write_bytes(b"previous")
        images = [fixture(target, ocr=True) for target in ("gfx1034", "gfx1100")]
        for expected in (False, True):
            dense = wmma("gfx1100") if expected else (DOT,)
            outputs = [subprocess.CompletedProcess([], 0, ocr_listing("gfx1034", DOT)),
                       subprocess.CompletedProcess([], 0, ocr_listing("gfx1100", *dense))]
            with (self.subTest(expected=expected), patch.object(compiler, "compile_one", side_effect=images),
                  patch.object(subprocess, "run", side_effect=outputs)):
                if expected:
                    self.build("LLVM objdump")
                    self.assertIn(b'{"gfx1034", "gfx1100"}', self.output.read_bytes())
                else:
                    with self.assertRaisesRegex(ValueError, "gfx1100 dense_pointwise.*WMMA"):
                        self.build("LLVM objdump")
                    self.assertEqual(self.output.read_bytes(), b"previous")
                self.assertEqual(list(self.output.parent.iterdir()), [self.output])

    def test_changed_abi_during_build_is_rejected(self):
        def changed(source, target, clang, lld, work):
            header.write_bytes(b"// changed\n")
            return fixture(target)

        for header in (self.abi, self.padding):
            with (self.subTest(header=header), patch.object(compiler, "compile_one", side_effect=changed),
                  self.assertRaisesRegex(ValueError, "ABI")):
                self.build()
            self.assertFalse(self.output.exists())

    def test_source_cannot_be_overwritten(self):
        for name in (self.source, self.abi, self.padding):
            self.output = name
            with self.assertRaisesRegex(ValueError, "separate"):
                self.build()


if __name__ == "__main__":
    unittest.main()
