"""Build the workers. Optionally package a Windows x64 download."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"


def build_workers(gpus, arch):
    options = ["cmake", "-S", ".", "-B", "build", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release"]
    if os.name == "nt":
        options += ["-DCMAKE_C_COMPILER=clang-cl"]
        if gpus and not os.getenv("CUDAHOSTCXX"):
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
    enabled = "ON" if gpus else "OFF"
    options += [f"-DKIT_CUDA={enabled}", f"-DKIT_OPENCL={enabled}"]
    if gpus:
        options.append(f"-DCMAKE_CUDA_ARCHITECTURES={arch}")
    subprocess.run(options, check=True)
    subprocess.run(["cmake", "--build", "build", "--parallel"], check=True)


def package():
    if sys.platform != "win32" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise RuntimeError("The download targets Windows x64.")
    release = ROOT / "dist"
    release.mkdir(exist_ok=True)
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--onefile",
                    "--name", "Run Matmul", "--workpath", str(BUILD / "freeze"),
                    "--distpath", str(BUILD / "launcher"), "--specpath", str(BUILD),
                    str(ROOT / "kit.py")], check=True)
    # Ship a real laptop run even when packaging on a machine without GPUs.
    preview = release / "example.html"
    shutil.copyfile(ROOT / "example.html", preview)
    archive = release / "matmul-kit-windows-x64.zip"
    temp = archive.with_suffix(".tmp")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED) as bundle:
        def add(file, name):
            bundle.write(file, "Matmul Kit/" + name)
        add(BUILD / "launcher/Run Matmul.exe", "Run Matmul.exe")
        add(preview, "example.html")
        for name in ("README.md", "LICENSE", "report.template.html"):
            add(ROOT / name, name)
        for folder in ("kernels", "vendor", "native", "docs"):
            for file in sorted((ROOT / folder).rglob("*")):
                if file.is_file():
                    add(file, file.relative_to(ROOT).as_posix())
        for name in ("cpu.exe", "intel.exe", "nvidia.exe", "workers.txt"):
            add(BUILD / "bin" / name, "bin/" + name)
        add(Path(sys.base_prefix) / "LICENSE.txt", "licenses/Python.txt")
        dist = importlib.metadata.distribution("PyInstaller")
        license_file = next(f for f in dist.files if f.name == "COPYING.txt")
        add(dist.locate_file(license_file), "licenses/PyInstaller.txt")
        add(Path(os.environ["CUDA_PATH"]) / "EULA.txt", "licenses/CUDA.txt")
    temp.replace(archive)
    print(f"Created {archive}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", action="store_true", help="Also build Intel OpenCL and NVIDIA CUDA")
    parser.add_argument("--package", action="store_true", help="Build all workers and the standalone Windows ZIP")
    parser.add_argument("--cuda-arch", default="61", help="CMake CUDA architectures (default: 61 for the MX330)")
    args = parser.parse_args()
    os.chdir(ROOT)
    build_workers(args.gpus or args.package, args.cuda_arch)
    if args.package:
        package()


if __name__ == "__main__":
    main()
