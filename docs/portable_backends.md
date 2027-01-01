# Portable processing and recognition

OkuFlow chooses image processing and text recognition independently. A working
GPU effect does not establish that an OCR model runs on that adapter.
See [GPU families, features and fallback limits](gpu_support.md).

| Workload | Automatic order |
| --- | --- |
| Live camera and media enhancement | CUDA, AMD HIP, DirectCompute, Vulkan, CPU |
| Ultra Clear Text | TensorRT, AMD HIP, DirectML, Vulkan, ONNX Runtime CPU, Windows OCR |
| Optional Math | TensorRT with TF32 permitted (L and plus-L), DirectML, ONNX Runtime CPU |

HIP, DirectCompute and Vulkan compile the same image operations from
`effects.hlsl`. HIP uses a small C++ adapter for the vector types and workgroup
memory. Windows uses D3D11 compute
on hardware adapters, and the Vulkan SDK's glslc compiles the shader to SPIR-V
at build time. The Windows viewer still requires Direct3D 12. A Vulkan backend
alone does not provide a Linux or Arm build. The WinGet package description
therefore lists Direct3D 12 as the viewer requirement and describes CPU
fallback for both enhancement and recognition.

## Scope and differences

- The worker keeps the latest pending frame, a running job and one completed
  frame. Source changes invalidate pending results and temporal history. A
  failed dispatch retries the original owned pixels on a lower provider.
  A cooldown lets a previously failed GPU recover without probing every frame.
  The worker keeps its device across source changes and releases it after ten
  seconds without a new frame.
  After three device losses without one completed frame, DirectCompute stays
  off until OkuFlow restarts.
- Portable processing uses BGRA8. The CPU handles stabilization by translation,
  bump hold, screen correction and sampled image statistics. GPU passes include
  Gaussian blur, adaptive thresholding, local contrast, sharpening, reading
  colors and temporal blending. The CPU can run the same passes. Intermediate
  rounding and the sampled statistics can differ from CUDA.
- The portable spatial filters use NIS sharpening or RCAS at scene resolution.
  Selective sharpening and adaptive text use the same stroke-weight control.
  Hysteresis retains the previous ink mask separately from the displayed colors.
  The worker restores opaque pixels before presentation.
- The camera and a playing video have separate motion, hold, ink and temporal
  histories. A seek, archive change, pause, backward step or gap over half a
  second starts a fresh media history. A paused picture gets immediate screen
  correction. Pause, Back and Forward reuse the selected corners. Forward at
  the newest correction requests one more detection. Held pixels cannot provide
  an OCR overlay for a new video sample.
- On the portable path, **Enhanced zoom** uses cubic interpolation with a local
  range clamp to avoid halos. Strength controls edge contrast. Enabling it
  raises zoom to at least 1.33×, or 2× with the 2× option. Ultra mode works
  without magnification. The separate display image grows up to 2× within
  4096 × 2160, or 2560 × 1440 in Ultra mode, with axes swapped for portrait.
  Larger sources retain their native size. Panning, OCR, original capture and
  annotations keep source coordinates. NVIDIA Maxine uses its own neural model
  and performance override on CUDA. CUDA interop is also NVIDIA-specific.
- Ultra Clear Text processes neutral owned images. DirectML and CPU use one
  ONNX Runtime 1.24.4 library, one process environment and separate execution
  providers. DirectML 1.15.4 is a separate dependency. Hardware sessions refuse
  implicit CPU graph fallback. The CPU path needs no DirectML DLL.
- DirectML text recognition runs each pinned graph with FP16 weights and lets
  the card pick the best class per step. The last step, the class
  probabilities, stays FP32. FP16 rounds scores above 0.9998 to one, and words
  of overlapping regions then tie when they are merged. `EditPaddleGraph` makes this change in
  memory after the SHA-256 check, so the installed files stay the same. A blank
  run checks the result. If it fails, the FP32 form and then the unchanged graph
  follow on the same adapter. `OKUFLOW_UCT_DIRECTML_PRECISION=fp32` skips FP16
  for a comparison. Short lines use rows of 256 or 512 pixels, not always 1024.
- [Native AMD recognition](uct_amd.md) is enabled in release bundles and optional in development builds.
- Vulkan OCR uses ncnn 20261020 and pinned conversions of the medium models.
  Other selected GPU tiers skip Vulkan. The independent CPU model selection is
  preserved. Math has no ncnn conversion. If DirectML cannot run both
  partitions, it can still run the encoder with a CPU decoder. A final
  attempt uses CPU for both graphs. The setup probe checks compatibility,
  not recognition accuracy.

## Build and diagnose

Follow [the deployment guide](uct_distribution.md) to prepare the runtime,
model and SDK inputs. Run `scripts/prepare_uct_runtime.ps1` for the base SDK and
models. Use `scripts/prepare_portable_ocr.ps1` with the verified DirectML
package, ncnn SDK and converted graphs. Configure again after preparation.
Shipping builds require `OKUFLOW_REQUIRE_PORTABLE_GPU=ON` and the Vulkan SDK
with glslc. The official x64 ncnn libraries use the dynamic release MSVC
runtime. Debug builds omit ncnn. The native preflight launcher stays static.

Set `OKUFLOW_BACKEND` before launching to start at `amd` (HIP for both
workloads), `directml` or `directcompute` (DirectML for OCR and DirectCompute
for effects), `vulkan` or `cpu`. Lower fallbacks remain available. Unset the
variable for automatic selection. The override is process-local and does not
change saved settings. Existing GPU sessions are never switched by editing
the environment after launch.

The scoped CTest cases are `portable_geometry`, `portable_compute`,
`portable_amd`, `portable_directcompute`, `portable_vulkan` and
`uct_paddle_processing`. The hardware shader cases report a skip if no matching device is present.
For model acceptance use the built `uct_paddle_tests` executable with Qt on
PATH, `QT_QPA_PLATFORM=offscreen` and an absolute `OKUFLOW_UCT_ROOT`.

- Set `OKUFLOW_TEST_PORTABLE_OCR=1` and run `optionalPortableOcr` to request
  real recognition on each provider. Each row must initialize that provider.
- For `optionalPortableFailover`, start at `directml` and use an isolated
  copy without DirectML.dll. Set `OKUFLOW_TEST_FALLBACK` to
  `PaddleOCR / Vulkan`, or `PaddleOCR / ONNX CPU` if ncnn graphs are absent.
  The check covers both the automatic worker and the setup transaction.
- Point `OKUFLOW_TEST_PORTABLE_MATH` at a directory of verified formula packs
  named after their models. Run `optionalPortableMath` in separate processes
  starting at `directml` and `cpu`. Inspect the reported placement for each
  graph pair. This verifies bounded execution and setup only.

Clear diagnostic overrides before running the shipping matrix. Keep measured
hardware coverage separate from the list of supported APIs.
