"""Verify the actual HIP OCR and image kernels in a Windows executable, offline."""
from pathlib import Path
import struct
import sys

if __package__:
    from . import compile as compiler
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import compile as compiler


def verify(executable: bytes) -> list[str]:
    names = {value: key for key, value in compiler.MACHINES.items()}
    found = set()
    header = b"\x7fELF\x02\x01\x01\x40\x03"
    offset = 0
    while (offset := executable.find(header, offset)) != -1:
        if offset + 64 > len(executable):
            raise ValueError("Truncated AMD code object")
        sections, flags = struct.unpack_from("<QI", executable, offset + 40)
        size, count = struct.unpack_from("<HH", executable, offset + 58)
        end = offset + sections + size * count
        target = names.get(flags)
        if target is None or target in found or end > len(executable):
            raise ValueError(f"Unexpected, duplicate or truncated HIP object at {offset}")
        compiler.validate(executable[offset:end], target, ocr=True)
        found.add(target)
        offset = end
    missing = compiler.MACHINES.keys() - found
    if missing:
        raise ValueError(f"Missing HIP code for {', '.join(sorted(missing))}")
    return sorted(found)


if __name__ == "__main__":
    print(",".join(verify(Path(sys.argv[1]).read_bytes())))
