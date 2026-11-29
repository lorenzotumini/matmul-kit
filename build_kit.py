"""Build the workers. Optionally package a Windows x64 download."""
import argparse
import hashlib
import importlib.metadata
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from urllib.request import urlopen
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"


def windows_openblas():
    """Get the LP64 import library, headers, and matching redistributable DLL."""
    version = "0.3.30"
    archive = BUILD / f"OpenBLAS-{version}-x64.zip"
    root = BUILD / f"OpenBLAS-{version}"
    expected = "8b04387766efc05c627e26d24797ec0d4ed4c105ec14fa7400aa84a02db22b66"
    BUILD.mkdir(exist_ok=True)
    if not archive.exists() or hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        url = f"https://github.com/OpenMathLib/OpenBLAS/releases/download/v{version}/{archive.name}"
        print(f"Downloading OpenBLAS {version} for Windows x64...", flush=True)
        with urlopen(url, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError("OpenBLAS download failed its SHA-256 check.")
        archive.write_bytes(data)
    with ZipFile(archive) as bundle:
        for member in ("include/cblas.h", "include/openblas_config.h",
                       "lib/libopenblas.lib", "bin/libopenblas.dll"):
            bundle.extract(member, root)
    return root


def build_workers(cuda, opencl, arch, package_build):
    options = ["cmake", "-S", ".", "-B", "build", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release"]
    if os.name == "nt":
        if platform.machine().lower() not in {"amd64", "x86_64"}:
            raise RuntimeError("The Windows builder targets x64. Use Docker for a portable CPU build.")
        blas = windows_openblas()
        options += ["-DCMAKE_C_COMPILER=clang-cl", f"-DKIT_CBLAS_INCLUDE={blas / 'include'}",
                    f"-DKIT_OPENBLAS_LIB={blas / 'lib/libopenblas.lib'}"]
        if cuda and not os.getenv("CUDAHOSTCXX"):
            finder = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
            install = subprocess.check_output([
                finder, "-latest", "-products", "*", "-version", "[17.0,18.0)",
                "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property", "installationPath",
            ], text=True).strip()
            hosts = sorted(Path(install).glob("VC/Tools/MSVC/*/bin/Hostx64/x64/cl.exe"))
            if not hosts:
                raise RuntimeError("CUDA needs Visual Studio 2022 C++ Build Tools or an explicit CUDAHOSTCXX.")
            options.append(f"-DCMAKE_CUDA_HOST_COMPILER={hosts[-1]}")
    options += ["-DKIT_CUDA=" + ("ON" if cuda else "OFF"),
                "-DKIT_OPENCL=" + ("ON" if opencl else "OFF")]
    options.append("-DKIT_REQUIRE_LIBRARIES=" + ("ON" if package_build else "OFF"))
    if package_build:
        options.append("-DKIT_CLBLAST=ON")
    if cuda:
        options.append(f"-DCMAKE_CUDA_ARCHITECTURES={arch}")
    subprocess.run(options, check=True)
    subprocess.run(["cmake", "--build", "build", "--parallel", "4"], check=True)
    if os.name == "nt":
        runtime = BUILD / "bin"
        shutil.copy2(blas / "bin/libopenblas.dll", runtime)
        omp = Path(shutil.which("clang-cl")).with_name("libomp.dll")
        if omp.is_file() or package_build:
            shutil.copy2(omp, runtime)
        if cuda:
            cuda = Path(os.environ["CUDA_PATH"]) / "bin"
            for pattern in ("cublas64_*.dll", "cublasLt64_*.dll"):
                matches = list(cuda.glob(pattern))
                if len(matches) != 1:
                    raise RuntimeError(f"Expected one {pattern} in {cuda} for the CUDA worker.")
                shutil.copy2(matches[0], runtime)



def package():
    release = ROOT / "dist"
    release.mkdir(exist_ok=True)
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--onefile",
                    "--name", "Run Matmul", "--workpath", str(BUILD / "freeze"),
                    "--distpath", str(BUILD / "launcher"), "--specpath", str(BUILD),
                    str(ROOT / "kit.py")], check=True)
    # Ship a real laptop run even when packaging on a machine without GPUs.
    archive = release / "matmul-kit-windows-x64.zip"
    temp = archive.with_suffix(".tmp")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED) as bundle:
        def add(file, name):
            bundle.write(file, "Matmul Kit/" + name)
        add(BUILD / "launcher/Run Matmul.exe", "Run Matmul.exe")
        for name in ("README.md", "LICENSE", "example.json", "dashboard.py", "requirements-dashboard.txt"):
            add(ROOT / name, name)
        for folder in ("kernels", "native", "docs"):
            for file in sorted((ROOT / folder).rglob("*")):
                if file.is_file():
                    add(file, file.relative_to(ROOT).as_posix())
        for name in ("cpu.exe", "intel.exe", "nvidia.exe", "workers.txt"):
            add(BUILD / "bin" / name, "bin/" + name)
        for name in ("libopenblas.dll", "libomp.dll"):
            add(BUILD / "bin" / name, "bin/" + name)
        for file in (Path(os.environ["CUDA_PATH"]) / "bin").glob("cublas*64_*.dll"):
            add(BUILD / "bin" / file.name, "bin/" + file.name)
        add(BUILD / "_deps/matmul_clblast-src/LICENSE", "licenses/CLBlast.txt")
        # Keep third-party notices in the binary distribution without vendoring
        # the files in the source tree. Verify the downloaded copies.
        notices = (
            ("OpenBLAS.txt", "https://raw.githubusercontent.com/OpenMathLib/OpenBLAS/v0.3.30/LICENSE",
             "190b5a9c8d9723fe958ad33916bd7346d96fab3c5ea90832bb02d854f620fcff"),
            ("LLVM-OpenMP.txt", "https://raw.githubusercontent.com/llvm/llvm-project/llvmorg-22.1.3/LICENSE.TXT",
             "8d85c1057d742e597985c7d4e6320b015a9139385cff4cbae06ffc0ebe89afee"),
        )
        for name, url, expected in notices:
            with urlopen(url, timeout=30) as response:
                notice = response.read()
            if hashlib.sha256(notice).hexdigest() != expected:
                raise RuntimeError(f"License download failed its SHA-256 check: {name}")
            bundle.writestr("Matmul Kit/licenses/" + name, notice)
        add(Path(sys.base_prefix) / "LICENSE.txt", "licenses/Python.txt")
        dist = importlib.metadata.distribution("PyInstaller")
        license_file = next(f for f in dist.files if f.name == "COPYING.txt")
        add(dist.locate_file(license_file), "licenses/PyInstaller.txt")
        add(Path(os.environ["CUDA_PATH"]) / "EULA.txt", "licenses/CUDA.txt")
    temp.replace(archive)
    print(f"Created {archive}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    gpu_options = parser.add_mutually_exclusive_group()
    gpu_options.add_argument("--gpus", action="store_true", help="Also build Intel OpenCL and NVIDIA CUDA")
    gpu_options.add_argument("--cuda-only", action="store_true",
                             help="Add NVIDIA CUDA to the CPU build without requiring OpenCL")
    gpu_options.add_argument("--opencl-only", action="store_true",
                             help="Add Intel OpenCL to the CPU build without requiring CUDA")
    parser.add_argument("--package", action="store_true", help="Build all workers and the standalone Windows ZIP")
    parser.add_argument("--cuda-arch", help="CMake CUDA architectures (default: native for --cuda-only, otherwise 61)")
    args = parser.parse_args()
    if args.package and sys.platform != "win32":
        parser.error("The ZIP is built on Windows x64. Use the Dockerfile for a CPU image.")
    if args.package and (args.cuda_only or args.opencl_only):
        parser.error("--package includes both GPU workers and cannot be combined with a single-GPU build option.")
    os.chdir(ROOT)
    cuda = args.gpus or args.cuda_only or args.package
    opencl = args.gpus or args.opencl_only or args.package
    arch = args.cuda_arch or ("native" if args.cuda_only else "61")
    build_workers(cuda, opencl, arch, args.package)
    if args.package:
        package()


if __name__ == "__main__":
    main()
