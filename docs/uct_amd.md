# Native AMD processing and text recognition

Ultra Clear Text can run its PP-OCRv6 models on a Radeon through HIP, the
compute interface of the AMD display driver. Windows release bundles enable it. Development builds can opt in.
If the driver, kernels or weights are unavailable, the same picture goes to DirectML.
The same build also runs the [portable image passes](portable_backends.md)
through HIP. Image processing needs no model files. Its device, stream, retry
state and fallback to DirectCompute are independent of recognition.

## When it is used

`OpenAmdSessions` in `src/common/uct_amd.cpp` opens the path only if all of
these hold:

- OkuFlow was built with `OKUFLOW_ENABLE_AMD=ON`.
- Windows ranks a Radeon first, or `OKUFLOW_BACKEND=amd` selects the first
  Radeon on a mixed system. DXGI and HIP must agree on the adapter LUID.
  The supported architectures are `gfx1030` to `gfx1036`, `gfx1100` to `gfx1103`,
  `gfx1150` to `gfx1153`, `gfx1200` and `gfx1201`. A supported name means that
  the kernels compile for it. See [hardware tests](#hardware-tests) for tested cards.
- The display driver has installed `amdhip64_7.dll` or `amdhip64_6.dll` in the
  Windows system folder. No AMD SDK is needed.
- Each of the nine Tiny, Small and Medium detector and recognizer combinations
  needs its two matching weight files in the `amd` folder of the model root with the
  size and SHA-256 compiled into `src/amd/recipes.hpp`.
- The kernels pass their startup check on generated numbers (`verify.cpp`).

The status text is `PaddleOCR / AMD HIP` and names the card, its architecture
and the HIP version. The separate `AMD HIP` image status describes effects
only. A neutral passthrough frame can report CPU even while OCR runs on HIP. `OKUFLOW_BACKEND=amd`
starts at this step, and `OKUFLOW_BACKEND=directml` skips it.

## Faults

Recognition runs inside the application, so a GPU fault must not end it. If a
call fails, the AMD session retires and DirectML takes the picture. If the
driver cannot prove that the GPU has stopped, the runtime counts as lost. It
then refuses new work and keeps its memory until OkuFlow exits, because the GPU
may still write to it. The driver library stays loaded for the same reason.

## Build

The kernels are compiled for every supported architecture during the build and
embedded in the program. This needs Clang, LLD and llvm-objdump 21 with the
AMDGPU target, and Python 3. An AMD card is not needed.

```text
cmake ... -DOKUFLOW_ENABLE_AMD=ON
    -DOKUFLOW_AMD_CLANG=<clang> -DOKUFLOW_AMD_LLD=<ld.lld> -DOKUFLOW_AMD_OBJDUMP=<llvm-objdump>
```

`OKUFLOW_AMD_TARGETS=gfx1034` builds one architecture for development.
For Windows, `python -B tools/amd/windows_llvm.py --root .work/sdk/llvm-21`
prepares the compiler and its dependencies in a fresh directory. Use the
primary checkout's shared `sdk` folder when working in a linked checkout.
Install the x64 Microsoft Visual C++ runtime first. Python 3.11–3.13 also
need the `zstandard` package. Python 3.14 has built-in support.

The weights come from the same pinned PP-OCRv6 files as every other backend:

```text
python -B tools/amd/prepare.py --models <model root>
```

Prepare all six pinned ONNX sources in the model root first. The tool needs
NumPy and onnx. It verifies each source, compares the generated recipes and
packed hashes with the checked-in header, then stages all six files under
`amd/`. A partial or stale set fails before installation. The normal build needs
no models. Maintainers changing the conversion can explicitly regenerate the
header with `--header src/amd/recipes.hpp`.

Tiny uses its own 6,906-class dictionary and 256, 512 or 1024 input columns
with the DirectML right margin. Small and Medium restore neutral padding for
a 1024-column canvas. All return best-class scores in input order.

## Tests

- `uct_portable_text_contract`: graph changes, decoding, sampling, row order
  and cancellation. Needs no card or model.
- `uct_amd_verify-*`: allocation errors, unsupported cards and embedded code.
- `uct_amd_hip_runtime`: runs a small kernel on a Radeon. It reports a skip
  without one. `OKUFLOW_TEST_REQUIRE_AMD=1` turns the skip into a failure.
- `uct_amd_model_tool` and `tools/amd/test_prepare.py`: the build tools.
- `portable_amd` checks the shared shader against the CPU and verifies that
  the asynchronous camera and playback worker actually selected HIP.
- `optionalPortableOcr` in `uct_paddle_tests` exercises all nine pairs on HIP
  and DirectML when `OKUFLOW_TEST_PORTABLE_OCR=1`. The short `amd` and
  `directml` rows use Medium/Medium. Other rows include both tier names,
  for example `optionalPortableOcr:amd-small-tiny`.

## Imported files

Source: OkuRead, commit `a8d7bc95f8dd35782673788dc765952212ab32b4`. Both
projects have the same owner. Names changed from `okuread` to `okuflow` everywhere.

| File here | File in OkuRead | Other changes |
| --- | --- | --- |
| `src/amd/kernels.cpp`, `kernel_abi.hpp`, `objects.hpp`, `padding.hpp`, `model.hpp` | `src/amd/` | Small detector, Tiny recognizer and shared image passes |
| `src/amd/network.cpp`, `network.hpp`, `verify.cpp` | `src/amd/` | Host input only. No full class scores, tracing, margins or shared code library. Uploads use page-locked memory. |
| `src/amd/hip_runtime.cpp`, `hip_runtime.hpp` | `src/amd_hip_runtime.cpp`, `include/okuread/amd_hip_runtime.hpp`, `amd_driver_files.hpp` | No Direct3D 12 sharing or events. A lost GPU keeps its memory and no longer ends the process. |
| `tools/amd/compile.py`, `test_compile.py`, `rec_means.bin` | `tools/amd/` | Added image kernel verification |
| `tools/amd/prepare.py`, `test_prepare.py`, `calibrate.py` | `tools/amd/` | Reads `scripts/uct/pins.json`, packs all six graphs and verifies compiled recipes |
| `cmake/Amd.cmake` | `cmake/Amd.cmake` | Only the library and its kernels |
| `tests/amd_hip_runtime_tests.cpp`, `amd_test_object.hpp`, `amd_hip_vector.c` | `tests/` | Embedded test code only, smaller runtime interface |

`src/amd/recipes.hpp` is generated. `src/common/uct_amd.cpp` and
`src/common/uct_onnx_edit.cpp` are new. They replace OkuRead's worker process
and its prepared model files. The later comparison used OkuRead `c8c1804`.
`src/amd/adapter.hpp`, `src/amd/effects.hpp` and `src/processing/amd_compute.cpp`
are local implementations using the existing OkuFlow image shader.
The Windows compiler pins and extraction code in
`tools/amd/windows_llvm.py` adapt `tools/ci/portable_inputs.py` from OkuRead
commit `c8c1804ebd73afc7466d5083d99630f8dc2a863b`. These tools stay on the build PC.

Not imported: screen capture, Direct3D 12 sharing, the screen tile layout, text
layout on the GPU and the rule that removed false spaces. OkuFlow never had the
rule that caused those spaces.

No AMD header, library or tool is part of OkuFlow. `hip_runtime.cpp` declares
the few driver functions that it calls.

## Hardware tests

The Radeon RX 6400 ran the Windows device tests on generated images.
