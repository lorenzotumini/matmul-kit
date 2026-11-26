# Matmul experiment kit

Run the same matrix multiplication on your CPU, Intel integrated GPU and NVIDIA GPU. Open the local HTML report, choose a matrix size, and compare how long each implementation took to deliver the answer.

![A workload selector and a horizontal timing chart comparing CPU, Intel OpenCL and NVIDIA CUDA methods](docs/preview.png)

[Open the example report](example.html) locally to try the chart with a completed run.

## Run the Windows x64 download

1. Extract the entire `matmul-kit-windows-x64.zip` into a writable folder.
2. Open **Run Matmul.exe**. A console shows which device is running. The finished **report.html** opens in your browser.
3. Switch workloads in the chart. All bars in a view share one time scale. You can send someone the HTML file by itself.

**example.html** in the ZIP is a completed laptop run you can open immediately. The download includes its own Python runtime and precompiled workers. Optional GPU workers use the graphics drivers installed on the machine. Missing hardware appears in the report. Calculation errors stop the run with a diagnostic.

Read [One matrix product, three ways to share the work](GUIDE.md) alongside the [kernels](kernels/). The examples cover loop order, CPU threads and GPU tiling.

To run a single device or choose where the report goes, use PowerShell in the extracted folder:

```powershell
& ".\Run Matmul.exe" --device cpu --output cpu.html --no-open
```

The other device choices are `intel` and `nvidia`. Running again replaces the chosen report after a successful run.

## Build from source

The native workers measure the calculation. Python runs them and turns their measurements into one offline HTML file. To build the CPU worker, install Python 3.10+, CMake 3.21+, Ninja and a C++17 compiler. On Windows use 64-bit LLVM (`clang-cl`) with the Visual Studio C++ Build Tools and Windows SDK. From the repo root run

```sh
python build_kit.py
python kit.py
```

For the full Windows kit, add the OpenCL development headers and import library, NVIDIA CUDA Toolkit 12.4 and Visual Studio 2022 C++ Build Tools. The CUDA toolkit on the development laptop also supplies the OpenCL headers and import library. Use `python build_kit.py --gpus` to build both GPU workers. The default CUDA target is compute capability 6.1 with PTX. Pick another target with, for example, `--cuda-arch 86` when building for a different card. Individual backends can also be enabled in CMake with `KIT_OPENCL` and `KIT_CUDA`.

Create the download in a Windows x64 Python virtual environment:

```sh
python -m pip install pyinstaller
python build_kit.py --package
```

The ZIP and example report are written under `dist/`. The bundled example is a recorded run on the development laptop. The Windows x64 download uses Python 3.12, clang-cl, CUDA 12.4 and PyInstaller. To repeat a CPU-only source run after building a GPU kit, use `python kit.py --device cpu`.
