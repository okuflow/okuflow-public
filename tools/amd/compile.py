"""Compile AMDGPU kernels offline and embed their exact ISA code objects in one C++ source file."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src/amd/kernels.cpp"
# Kept in sync with both Program and Session::probe by test_compile.py.
OCR_KERNELS = frozenset("""
    image_pass verify_execution stem stem_join pointwise convolve heatmap classifier depthwise max_concat channel_mean
    scale residual up_add pyramid pool normalize attention softmax filter_strip dense_pointwise narrow
    convolve16 convolve32 convolve64 class_scores merge_scores
""".split())
RDNA2_KERNELS = frozenset(("quant_filter", "quant_rows", "byte_product"))
# LLVM EF_AMDGPU_MACH_AMDGCN_* values, checked against the runtime by test_compile.py.
MACHINES = {
    "gfx1030": 0x36, "gfx1031": 0x37, "gfx1032": 0x38, "gfx1033": 0x39,
    "gfx1034": 0x3E, "gfx1035": 0x3D, "gfx1036": 0x45,
    "gfx1100": 0x41, "gfx1101": 0x46, "gfx1102": 0x47, "gfx1103": 0x44,
    "gfx1150": 0x43, "gfx1151": 0x4A, "gfx1152": 0x55, "gfx1153": 0x58,
    "gfx1200": 0x48, "gfx1201": 0x4E,
}


def select_targets(arguments: list[str] | None) -> list[str]:
    if arguments is None:
        return list(MACHINES)
    names = [name.strip() for value in arguments for name in re.split("[,;]", value)]
    if not names or any(name not in MACHINES for name in names):
        raise ValueError(f"Expected one or more supported AMD targets from {', '.join(MACHINES)}.")
    if len(names) != len(set(names)):
        raise ValueError("Duplicate AMD target.")
    return [name for name in MACHINES if name in names]


def metadata_string(value: bytes) -> bytes:
    """LLVM's canonical MessagePack encoding for our short ASCII metadata fields."""
    length = len(value)
    if length < 32:
        return bytes([0xA0 + length]) + value
    if length <= 255:
        return bytes([0xD9, length]) + value
    raise ValueError("Unexpectedly long AMDGPU metadata field.")


def kernels_for(target: str) -> frozenset[str]:
    return OCR_KERNELS | RDNA2_KERNELS if target.startswith("gfx103") else OCR_KERNELS


def check_kernel_metadata(desc: bytes, target: str) -> None:
    """Check LLVM's MessagePack records for our linked wave32 kernels."""
    kernels = kernels_for(target)
    for kernel in sorted(kernels):
        symbol = (kernel + ".kd").encode("ascii")
        if desc.count(b"\xa7.symbol" + metadata_string(symbol)) != 1:
            raise ValueError(f"{target}: expected one kernel descriptor for {kernel}")
    count = len(kernels)
    if (desc.count(b"\xa7.symbol") != count or desc.count(b"\xaf.wavefront_size\x20") != count or
            desc.count(b"\xb8.max_flat_workgroup_size\xcc\x80") != count - 1 or
            desc.count(b"\xb8.max_flat_workgroup_size\xcd\x01\x00") != 1):
        raise ValueError(f"{target}: expected {count} wave32 kernels with one 256-thread image pass and 128-thread OCR groups")


def validate(data: bytes, target: str, *, ocr: bool = False) -> None:
    """Require an ELF64 shared AMD HSA v5 object and matching LLVM target metadata."""
    if len(data) < 64 or len(data) % 8 or data[:9] != b"\x7fELF\x02\x01\x01\x40\x03":
        raise ValueError(f"{target} has an invalid AMD HSA v5 header.")
    kind, machine, version, _, ph, sh, flags, size, ps, pn, ss, sn, _ = struct.unpack_from(
        "<HHIQQQIHHHHHH", data, 16)
    if (kind, machine, version, flags) != (3, 224, 1, MACHINES[target]):
        raise ValueError(f"{target} has an unexpected ELF machine or ISA.")
    if (size != 64 or ps != 56 or not pn or ph < size or ph + pn * ps > sh or
            ss != 64 or not sn or sh + sn * ss != len(data)):
        raise ValueError(f"{target} has invalid ELF table bounds.")
    # LLVM's legacy triple fits in a MessagePack fixstr. Newer AMD Clang
    # specifies the subarchitecture as well and writes a longer str8 value.
    legacy = f"amdgcn-amd-amdhsa--{target}".encode("ascii")
    current = f"amdgpu{target[3:5]}.{target[5:]}-amd-amdhsa-unknown-{target}".encode("ascii")
    key = b"\xadamdhsa.target"
    expected = (key + metadata_string(legacy), key + metadata_string(current))
    metadata = executable = False
    for i in range(pn):
        section, perms, offset, _, _, length, _, _ = struct.unpack_from("<IIQQQQQQ", data, ph + i * ps)
        if offset + length > len(data):
            raise ValueError(f"{target} has a truncated ELF segment.")
        if section == 1 and perms & 1 and length:  # PT_LOAD, PF_X
            executable = True
        if section == 4:  # PT_NOTE
            notes = data[offset:offset + length]
            pos = 0
            while pos + 12 <= len(notes):
                namesz, descsz, tag = struct.unpack_from("<III", notes, pos)
                pos += 12
                owner = notes[pos:pos + namesz]
                pos += (namesz + 3) & ~3
                if pos + descsz > len(notes):
                    raise ValueError(f"{target} has a truncated ELF note.")
                desc = notes[pos:pos + descsz]
                if tag == 32 and owner == b"AMDGPU\0":
                    if (metadata or b"amdhsa.kernels" not in desc or desc.count(key) != 1 or
                            not any(record in desc for record in expected)):
                        raise ValueError(f"{target} has inconsistent AMDGPU kernel metadata.")
                    if ocr:
                        check_kernel_metadata(desc, target)
                    metadata = True
                pos += (descsz + 3) & ~3
    if not executable or not metadata:
        raise ValueError(f"{target} lacks matching AMDGPU kernel metadata or executable code.")


def waits_for_lds(op: str, args: str, gfx12: bool) -> bool:
    if gfx12:
        if op == "s_wait_dscnt":
            return int(args, 0) == 0
        if op in ("s_wait_loadcnt_dscnt", "s_wait_storecnt_dscnt"):
            # In these combined GFX12 waits, DScnt occupies bits 0..5.
            return int(args, 0) & 0x3F == 0
        return False
    if op == "s_waitcnt_lgkmcnt":
        return args in ("null, 0", "null, 0x0")
    return op == "s_waitcnt" and (args in ("0", "0x0") or "lgkmcnt(0)" in args.split())


def check_dense_pointwise(target: str, entries: dict[int, str], code: dict, reachable: set[int]) -> None:
    """Check the linked wave32 implementation, counting each reachable PC once."""
    if list(entries.values()).count("dense_pointwise") != 1:
        raise ValueError(f"{target}: expected one dense_pointwise kernel")
    if target.startswith("gfx103"):
        # RDNA 2 cannot execute WMMA. Reject it anywhere in the image, even
        # on a path that our control-flow walk did not have to take.
        if any(op.startswith("v_wmma") for _, op, _, _ in code.values()):
            raise ValueError(f"{target}: unexpected WMMA on RDNA 2")
        if not any(code[pc][1] in ("v_dot2c_f32_f16", "v_dot2_f32_f16") for pc in reachable):
            raise ValueError(f"{target}: dense_pointwise lacks a reachable FP16 dot product")
        return

    # The mnemonic is the same on RDNA 3 and 4. Each RDNA 3/3.5 input
    # occupies eight VGPRs, whereas RDNA 4 distributes it across two lanes.
    fragment = 4 if target.startswith("gfx12") else 8
    products = 0
    for pc in sorted(reachable):
        _, op, args, next_pc = code[pc]
        if not op.startswith("v_wmma"):
            continue
        operands = [re.fullmatch(r"v\[(\d+):(\d+)\]", arg.strip()) for arg in args.split(",")]
        widths = [int(m[2]) - int(m[1]) + 1 if m else 0 for m in operands]
        if (op != "v_wmma_f32_16x16x16_f16" or next_pc != pc + 8
                or widths != [8, fragment, fragment, 8]):
            raise ValueError(f"{target} dense_pointwise at 0x{pc:x}: unexpected WMMA instruction {op} {args}")
        products += 1
    # The unrolled 32x32 wave tile needs four 16x16 products. Allow LLVM to
    # unroll additional iterations of the outer reduction loop.
    if products < 4:
        raise ValueError(f"{target} dense_pointwise: expected at least four reachable FP16-to-FP32 WMMA "
                         f"instructions, found {products}")


def check_lds(disassembly: str, target: str, *, require_dense: bool = False) -> tuple[int, int]:
    """Follow both sides of scalar branches, including loop backedges, in our leaf kernels."""
    gfx12 = target.startswith("gfx12")
    code = {}
    entries = {}
    kernel = ""
    for line in disassembly.splitlines():
        symbol = re.fullmatch(r"([0-9A-Fa-f]+) <(.+)>:", line)
        if symbol:
            kernel = symbol[2]
            entries[int(symbol[1], 16)] = kernel
        elif kernel and line.strip():
            # AMDGPU llvm-objdump -d prints the PC and encoded words after //.
            asm, _, raw = line.partition("//")
            address, _, words = raw.partition(":")
            encoded = words.split("<", 1)[0].split()
            instruction = asm.split(maxsplit=1)
            if not encoded or any(not re.fullmatch(r"[0-9A-Fa-f]{8}", word) for word in encoded) or not instruction:
                raise ValueError(f"{target} {kernel}: unrecognized disassembly: {line}")
            pc = int(address, 16)
            if pc in code:
                raise ValueError(f"{target} {kernel}: repeated instruction at 0x{pc:x}")
            args = instruction[1].rstrip() if len(instruction) > 1 else ""
            code[pc] = kernel, instruction[0], args, pc + 4 * len(encoded)

    writes, barriers, dense, packed = set(), set(), set(), set()
    for entry, kernel in entries.items():
        # A barrier must also retire loads before other waves can reuse
        # their LDS locations. Merge equivalent paths but keep one PC
        # and the kind of access for diagnostics.
        pending = [(entry, None, False)]
        seen = set()
        while pending:
            pc, access, signaled = pending.pop()
            state = pc, access is not None, signaled
            if state in seen:
                continue
            seen.add(state)
            where = f"{target} {kernel} at 0x{pc:x}"
            if pc not in code or code[pc][0] != kernel:
                raise ValueError(f"{where}: missing instruction or branch outside kernel")
            if kernel == "dense_pointwise":
                dense.add(pc)
            elif kernel == "byte_product":
                packed.add(pc)
            _, op, args, next_pc = code[pc]
            if op.startswith(("ds_read", "ds_load")):
                access = ("load", pc)
            elif op.startswith("ds_") and not op.startswith(("ds_swizzle", "ds_bpermute")):
                writes.add(pc)
                access = ("store", pc)
            elif waits_for_lds(op, args, gfx12):
                access = None
            elif op.startswith("s_barrier"):
                if access is not None:
                    raise ValueError(f"{where}: {op} without completed LDS wait after {access[0]} at 0x{access[1]:x}")
                expected = ("s_barrier_wait" if signaled else "s_barrier_signal") if gfx12 else "s_barrier"
                if op != expected:
                    raise ValueError(f"{where}: expected {expected}, got {op}")
                if not signaled:
                    barriers.add(pc)
                signaled = gfx12 and not signaled
            elif op == "s_endpgm":
                if signaled:
                    raise ValueError(f"{where}: missing s_barrier_wait")
                continue
            elif op == "s_branch" or op.startswith("s_cbranch_"):
                # SOPP displacement is a signed 16-bit word offset from PC+4.
                delta = int(args, 0)
                if delta >= 0x8000:
                    delta -= 0x10000
                pending.append((pc + 4 + 4 * delta, access, signaled))
                if op == "s_branch":
                    continue
            elif op.startswith(("s_call", "s_setpc", "s_swappc", "<", ".")):
                raise ValueError(f"{where}: unsupported instruction {op}")
            pending.append((next_pc, access, signaled))
    if not writes or not barriers:
        raise ValueError(f"{target}: expected LDS writes and barriers in the OCR kernels")
    if require_dense:
        check_dense_pointwise(target, entries, code, dense)
        if target.startswith("gfx103"):
            if list(entries.values()).count("byte_product") != 1 or not any(
                    code[pc][1] in ("v_dot4c_i32_i8", "v_dot4_i32_i8") for pc in packed):
                raise ValueError(f"{target}: byte_product requires a reachable signed DOT4")
        elif packed:
            raise ValueError(f"{target}: unexpected RDNA 2 byte projection")
    return len(writes), len(barriers)


def tool_env(work: Path) -> dict[str, str]:
    return dict(os.environ, TMPDIR=str(work), TEMP=str(work), TMP=str(work),
                CLANG_MODULE_CACHE_PATH=str(work / "modules"), XDG_CACHE_HOME=str(work))


def compile_one(source: Path, target: str, clang: str, lld: str, work: Path) -> bytes:
    obj, image = work / f"{target}.o", work / f"{target}.hsaco"
    env = tool_env(work)
    subprocess.run([
        clang, "--target=amdgcn-amd-amdhsa", f"-mcpu={target}", "-mcode-object-version=5",
        "-mno-wavefrontsize64", "-nogpulib", "-std=c++17", "-O3", "-ffp-contract=fast",
        "-fno-exceptions", "-fno-rtti", "-Wall", "-Werror", "-c", source, "-o", obj,
    ], check=True, env=env)
    subprocess.run([lld, "-shared", "--no-undefined", "--threads=1", obj, "-o", image],
                   check=True, env=env)
    return image.read_bytes()


def emit(output: Path, images: dict[str, bytes], *, ocr: bool = False) -> None:
    with output.open("w", encoding="ascii", newline="\n") as file:
        file.write('''// Generated by tools/amd/compile.py.
#include "amd/objects.hpp"
#include <bit>
#include <cstdint>

namespace okuflow::amd {
namespace {
static_assert(std::endian::native == std::endian::little);
''')
        for target, data in images.items():
            validate(data, target, ocr=ocr)
            file.write(f"constexpr std::uint64_t {target}[] = {{\n")
            words = struct.unpack(f"<{len(data) // 8}Q", data)
            for i in range(0, len(words), 8):
                file.write("    " + "".join(f"0x{w:x}ull," for w in words[i:i + 8]) + "\n")
            file.write("};\n")
        file.write("constexpr std::string_view names[] = {" +
                   ", ".join(f'"{target}"' for target in images) + "};\n")
        file.write('''} // namespace

std::span<const std::string_view> compiled_targets() noexcept { return names; }
std::span<const std::byte> code_object(std::string_view architecture) noexcept {
''')
        for target in images:
            file.write(f'    if (architecture == "{target}") return std::as_bytes(std::span{{{target}}});\n')
        file.write("    return {};\n}\n} // namespace okuflow::amd\n")


def build(source: Path, output: Path, clang: str, lld: str, targets: list[str],
          objdump: str | None = None) -> None:
    # Keep every temporary file beside the generated source, including LLVM
    # scratch. Replace the old translation unit only after all targets pass.
    source = source.absolute()
    sources = (source, source.with_name("kernel_abi.hpp"), source.with_name("padding.hpp"))
    if source == SOURCE:
        sources += (source.with_name("effects.hpp"), ROOT / "src/processing/effects.hlsl")
    if output.resolve() in (path.resolve() for path in sources):
        raise ValueError("The generated output must be separate from the device sources.")
    inputs = {path: path.read_bytes() for path in sources if path.is_file()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="amd-code-") as folder:
        work = Path(folder).absolute()
        images = {}
        for name in targets:
            images[name] = compile_one(source, name, clang, lld, work)
            if objdump is not None:
                listing = subprocess.run([objdump, "-d", f"--mcpu={name}", work / f"{name}.hsaco"],
                                         check=True, env=tool_env(work), stdout=subprocess.PIPE,
                                         encoding="utf-8", errors="replace")
                writes, barriers = check_lds(listing.stdout, name, require_dense=True)
                dense = "DOT2 and signed DOT4 without WMMA" if name.startswith("gfx103") else "FP16-to-FP32 WMMA"
                print(f"{name} verified {writes} LDS writes, {barriers} barriers and dense_pointwise {dense}.")
        generated = work / "objects.cpp"
        emit(generated, images, ocr=objdump is not None)
        if any(path.read_bytes() != original for path, original in inputs.items()):
            raise ValueError("Kernel source or ABI changed during compilation. Rebuild all selected targets.")
        if not output.exists() or output.read_bytes() != generated.read_bytes():
            generated.replace(output)
    print(f"Embedded {sum(map(len, images.values()))} bytes of AMD code for {', '.join(images)}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, required=True, help="generated .cpp file")
    parser.add_argument("--clang", default=shutil.which("clang-21") or "clang")
    parser.add_argument("--lld", default=shutil.which("ld.lld-21") or "ld.lld")
    parser.add_argument("--check-lds", action="store_true",
                        help="check LDS waits and the dense_pointwise ISA in every linked OCR image before embedding")
    parser.add_argument("--objdump", default=shutil.which("llvm-objdump-21") or "llvm-objdump",
                        help="LLVM disassembler used only with --check-lds")
    parser.add_argument("--targets", nargs="+", help="space, comma or semicolon separated subset, default all")
    args = parser.parse_args()
    try:
        build(args.source, args.output, args.clang, args.lld, select_targets(args.targets),
              args.objdump if args.check_lds else None)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"AMD kernel build failed. {error}\n")


if __name__ == "__main__":
    main()
