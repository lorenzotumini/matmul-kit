# Matmul experiment kit

How many ways can you multiply the same two matrices? Start with a dot product on one CPU thread. Change the order of two loops, give neighboring GPU threads a tile to share, then see how close the handwritten kernels get to a BLAS library on the same device.

[Open the example report](example.html) locally to explore a completed laptop run. The report is one offline HTML file. Pick a technique to see its speedup as the matrices grow, or choose a workload to compare the time each device took to return the answer.

![Combined kernels and BLAS libraries compared across three matrix sizes](docs/preview.png)

## Run the kit

| Download | What runs | What you need |
| --- | --- | --- |
| `matmul-kit-windows-x64.zip` | CPU, Intel OpenCL GPU and NVIDIA CUDA GPU | Windows x64 and a compatible driver for each GPU you use |
| `matmul-cpu.tar` | CPU, including OpenBLAS | Docker with Linux containers on x86-64 or ARM64 |

**Windows.** Extract the entire ZIP into a writable folder and open **Run Matmul.exe**. The report opens when the workers finish. The ZIP includes the runtime libraries, the readable kernel files, and a completed **example.html**. Unavailable GPU hardware appears in the report. For just one device, run `& ".\Run Matmul.exe" --device cpu` in PowerShell. Other choices are `intel` and `nvidia`.

**Docker.** From the folder containing the downloaded image, run these two commands in PowerShell, Bash or Zsh. The first imports the image once. The second writes **report.html** into the current folder. Open it in a browser.

~~~sh
docker load -i matmul-cpu.tar
docker run --rm -v "${PWD}:/out" matmul-cpu:1
~~~

The image contains both architectures. x86 SIMD kernels appear when the CPU and operating system support their instructions. ARM64 runs the portable kernels, threading, and OpenBLAS. The combined CPU entry uses cache blocking when the x86 paths are unavailable. Use the Windows kit for the GPU comparisons.

## Follow the experiments

| Article | What to look for |
| --- | --- |
| [One row, several ways to compute it](docs/cpu-rows.md) | Follow one output through a dot product, a row sweep, and two ways of sharing rows across CPU threads. |
| [How many times can we use one load?](docs/cpu-reuse.md) | Walk through cache blocking, packing, explicit SIMD and FMA, then keep a 4 × 16 output patch in registers. |
| [Sharing a tile on a GPU](docs/gpu-tiling.md) | Follow the same tile in CUDA and OpenCL. Give each thread four outputs, then change when the next tile is fetched. |
| [What would you actually run?](docs/combined-and-blas.md) | Trace a 256 × 256 multiply through all three combined kernels and compare each with OpenBLAS, CLBlast, or cuBLAS. |

Each technique has its own file in [kernels](kernels/). The [native workers](native/) handle allocations, timing and validation. Every displayed time is a completed host call. This includes the journey to and from GPU memory. **Combined vs BLAS** uses each device’s own combined kernel as its baseline. A library point at 2× means it returned the answer in half the time.

## Build from source

For a CPU build, install Python 3.10+, CMake 3.21+, Ninja and a C17 compiler. On Debian or Ubuntu, install `libopenblas-pthread-dev` for OpenBLAS and use GCC for OpenMP. On Windows x64, use LLVM with clang-cl and the Visual Studio C++ Build Tools and Windows SDK. The Windows builder downloads a pinned OpenBLAS binary. Run from the repository root.

~~~sh
python build_kit.py
python kit.py
~~~

With Docker and Compose you can also build the CPU image from this checkout using `docker compose run --build --rm cpu`. That writes **results/report.html**.

For the full Windows build, add the CUDA Toolkit 12.4, Visual Studio 2022 C++ Build Tools and an OpenCL SDK. The CUDA toolkit on the development laptop supplies the OpenCL headers and import library. Run `python build_kit.py --gpus`. CMake fetches CLBlast 1.7.0 and uses its default tuning database. The default CUDA build includes compute capability 6.1 code and PTX. Override it with, for example, `--cuda-arch 86` when building for a different target.

## Make the downloads

In a Windows x64 virtual environment, install PyInstaller and run `python build_kit.py --package` to write the ZIP to **dist/**. To build the CPU download locally with a multi-platform Docker builder and the containerd image store, run the following from the checkout.

~~~sh
docker buildx build --platform linux/amd64,linux/arm64 --provenance=false --load -t matmul-cpu:1 .
docker image save -o matmul-cpu.tar matmul-cpu:1
~~~

The manual **CPU image** workflow also builds and tests both architectures and produces a downloadable image archive. Select its **Publish to GHCR** option when you want a registry tag for a future release.
