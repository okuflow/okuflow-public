# Windows graphics and feature support

Use the same **Windows x64** installer or portable ZIP on NVIDIA, AMD and Intel
systems. A machine without a compute GPU can build the complete package.
Running the viewer still requires **Direct3D 12**. The CPU paths cover image
processing and recognition. They cannot replace the display device. Windows
Arm64, macOS and Linux have no native application build in this release.

## Which card can use which backend?

| Hardware | Fast path included in the package | Other options |
| --- | --- | --- |
| NVIDIA Turing and later, including compatible GTX 16 and RTX 20, 30, 40 and 50 series | CUDA effects, TensorRT OCR and optional Math | DirectCompute, DirectML, Vulkan, CPU |
| NVIDIA Pascal, including GTX 1070 | Generic Windows GPU processing | DirectCompute, DirectML, Vulkan, CPU |
| AMD Radeon RX 5000, RDNA 1 | Generic Windows GPU processing. No native HIP kernels for gfx101x | DirectCompute, DirectML, Vulkan, CPU |
| AMD Radeon RX 6000 and selected RDNA 2 integrated GPUs | HIP for gfx1030 through gfx1036 | DirectCompute, DirectML, Vulkan, CPU |
| AMD Radeon RX 7000 and selected RDNA 3 and 3.5 integrated GPUs | HIP for gfx1100 through gfx1103 and gfx1150 through gfx1153 | DirectCompute, DirectML, Vulkan, CPU |
| AMD Radeon RX 9000, RDNA 4 | HIP for gfx1200 and gfx1201 | DirectCompute, DirectML, Vulkan, CPU |
| Intel integrated and Arc GPUs with suitable drivers | DirectCompute effects, DirectML OCR and optional Math | Vulkan, CPU |
| No usable GPU compute provider | CPU effects and recognition | Windows OCR as the last text fallback |

Model names are examples. The adapter, driver, runtime, model and startup
checks determine actual availability. [NVIDIA compute capabilities](https://developer.nvidia.com/cuda-gpus)
in the CUDA 13.4 package are **7.5, 8.0, 8.6, 8.9, 9.0, 10.0, 10.3, 12.0 and
12.1**. Support for an instruction set does not guarantee TensorRT or Maxine
support. CUDA 12.9 development builds can also target 6.1.

Check the [AMD architecture list](https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html)
and [LLVM processor names](https://llvm.org/docs/AMDGPUUsage.html) for the GPU
code. [Native HIP](uct_amd.md) requires a matching DXGI adapter, the driver’s
system HIP 6 or 7 runtime, matching code and a successful startup probe. OCR
also requires the matching weights. [DirectML](https://learn.microsoft.com/en-us/windows/ai/directml/dml)
uses a compatible Direct3D 12 device. Vulkan requires a working Vulkan driver.

## What works when a provider is missing?

| Feature | NVIDIA path | AMD path | Generic GPU path | CPU or other fallback |
| --- | --- | --- | --- | --- |
| Live camera and media effects, contrast, sharpening, reading colors, ink masks, history | CUDA | HIP | DirectCompute or Vulkan | CPU image passes |
| Stabilization and screen correction | CUDA path | CPU geometry plus HIP effects | CPU geometry plus GPU effects | Translation, hold and screen correction on CPU |
| Enhanced zoom | Optional Maxine neural Super Resolution on compatible hardware | Bounded cubic zoom | Bounded cubic zoom | Bounded cubic zoom |
| Ultra Clear Text | TensorRT | HIP, all nine Tiny, Small and Medium detector and recognizer pairs | DirectML, or Vulkan via ncnn for Medium/Medium only | ONNX Runtime CPU with independent model choice, then Windows OCR |
| Optional Math recognition | TensorRT for supported models | DirectML | DirectML, with CPU decoder if needed | ONNX Runtime CPU with the Math pack |
| Video recording | Windows Media Foundation | Windows Media Foundation | Windows Media Foundation | H.264 when available. AV1 depends on encoders. RAM recap has a software H.264 path |
| Viewer | Direct3D 12 | Direct3D 12 | Direct3D 12 | No general CPU-only display mode |

The Medium OCR models are included. Tiny and Small require their original
[optional downloads](model_installation.md) before selection, even though
all six HIP weight files ship with the application. Math is a separate download.

CUDA interop, Maxine neural processing and its performance override are
NVIDIA-specific. Portable zoom uses a different algorithm. Math has no HIP or
Vulkan inference path. Processing and text recognition choose providers
independently. A status of AMD HIP for effects alone says nothing about OCR.
See [backend selection and recovery](portable_backends.md).

## Evidence and limits

The [release inventory](../scripts/windows-installer/release_targets.json)
lists nine CUDA and 17 HIP targets. Packaging checks the compiled application
for native code, including both OCR and effects kernels on every HIP target.
These checks work without a GPU. They establish code coverage only.

Development tests on a **Radeon RX 6400** ran all nine OCR pairs through HIP
and DirectML on generated images. The HIP driver check completed 65 launches.
On 80 generated camera-style images with 6,608 reference words, Small/Tiny
had 1,185 word errors on HIP and 1,164 on DirectML. Median first reads after
setup were 287.2 ms and 346.9 ms respectively. Removing HIP weights selected
DirectML. The RX 6400 and **GTX 1070** also ran DirectCompute and Vulkan image
tests. Vulkan OCR needs the OpenMP runtime and was unverified in that VM.
The separate [0.4.5 checks](windows_distribution.md#published-045-2027-01-01)
included RTX 4090 hardware tests. Other Radeon targets and Intel hardware
remain unverified here. A successful build cannot establish real-camera
quality, screen-reader behavior or driver compatibility on every card.
