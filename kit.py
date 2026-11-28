"""Run the native workers and write an offline report. Requires Python 3.10+."""
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import webbrowser

PACKAGED = getattr(sys, "frozen", False)
ROOT = Path(sys.executable if PACKAGED else __file__).resolve().parent
BIN = ROOT / "bin" if PACKAGED else ROOT / "build" / "bin"
DEVICES = {"cpu": "CPU", "intel": "Intel OpenCL", "nvidia": "NVIDIA CUDA"}


def cpu_name():
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if sys.platform == "linux":
        info = Path("/proc/cpuinfo")
        if info.is_file():
            for line in info.read_text(errors="replace").splitlines():
                key, _, value = line.partition(":")
                if key.strip() == "model name":
                    return value.strip()
    return platform.processor() or platform.machine()


def collect(key, built):
    executable = BIN / (key + (".exe" if os.name == "nt" else ""))
    entry = {"key": key, "label": DEVICES[key], "rows": []}
    if key not in built:
        return {**entry, "skip": "Worker omitted from this build."}
    if not executable.is_file():
        raise RuntimeError(f"Missing {executable.name}. Build the kit or extract the entire ZIP.")
    if key == "intel" and os.name == "nt":
        try:
            ctypes.WinDLL("OpenCL.dll")
        except OSError as error:
            if error.winerror != 126:
                raise
            return {**entry, "skip": "OpenCL driver unavailable."}

    print(f"Running {DEVICES[key]}...", flush=True)
    run = subprocess.run([executable], cwd=ROOT / "kernels", capture_output=True)
    if run.returncode == 77:
        return {**entry, "skip": run.stderr.decode(errors="replace").strip()}
    if run.returncode:
        detail = run.stderr.decode(errors="replace").strip() or f"worker exit {run.returncode}"
        raise RuntimeError(f"{DEVICES[key]} failed: {detail}")
    for line in run.stdout.decode(errors="replace").splitlines():
        fields = line.split("\t")
        if fields[0] == "device" and len(fields) == 2:
            entry["name"] = cpu_name() if key == "cpu" else fields[1]
            if key == "cpu" and os.getenv("MATMUL_CONTAINER"):
                entry["name"] += " · Linux container"
        elif fields[0] == "note" and len(fields) == 2:
            entry.setdefault("notes", []).append(fields[1])
        elif fields[0] == "result" and len(fields) == 7:
            _, method, m, n, k, elapsed, compute = fields
            ms = float(elapsed)
            if not math.isfinite(ms) or ms <= 0:
                raise ValueError(f"Invalid time from {key}: {elapsed}")
            compute_ms = float(compute)
            if not math.isfinite(compute_ms) or compute_ms < 0 or (key != "cpu" and compute_ms == 0):
                raise ValueError(f"Invalid compute time from {key}: {compute}")
            entry["rows"].append(dict(method=method, m=int(m), n=int(n), k=int(k), ms=ms, compute_ms=compute_ms or None))
        else:
            raise ValueError(f"Unexpected output from {key}: {line}")
    if not entry["rows"] or "name" not in entry:
        raise ValueError(f"Incomplete output from {key}")
    return entry


def write_report(devices, output):
    # The file can be shared on its own. Escape '<' inside inert script data.
    data = json.dumps(devices, allow_nan=False).replace("<", r"\u003c")
    template = (ROOT / "report.template.html").read_text(encoding="utf-8")
    chartjs = ROOT / "vendor/chartjs"
    library = (chartjs / "chart.umd.min.js").read_text(encoding="utf-8")
    license_text = (chartjs / "LICENSE.md").read_text(encoding="utf-8")
    report = template.replace("/* KIT_CHART_JS */", f"/*\n{license_text}\n*/\n{library}")
    report = report.replace("<!-- KIT_DATA -->", data)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        path.write_text(report, encoding="utf-8")
        path.replace(output)
    finally:
        path.unlink(missing_ok=True)


def main():
    args = argparse.ArgumentParser(description="Compare matrix multiplication techniques on this machine.")
    args.add_argument("--device", choices=["all", *DEVICES], default="all")
    args.add_argument("--output", type=Path, default=ROOT / "report.html")
    args.add_argument("--no-open", action="store_true", help="Save the report without opening a browser")
    options = args.parse_args()
    manifest = BIN / "workers.txt"
    if not manifest.is_file():
        raise RuntimeError("Workers missing. Run python build_kit.py or extract the entire ZIP.")
    built = manifest.read_text().splitlines()
    devices = [collect(key, built) for key in (DEVICES if options.device == "all" else [options.device])]
    for device in devices:
        if "skip" in device:
            print(f"{device['label']}: {device['skip']}")
    if not any(device["rows"] for device in devices):
        raise RuntimeError("No selected device could run.")
    output = options.output.resolve()
    write_report(devices, output)
    print(f"Saved {output}")
    if not options.no_open:
        webbrowser.open(output.as_uri())


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError) as error:
        print(error, file=sys.stderr)
        if PACKAGED and len(sys.argv) == 1 and sys.stdin.isatty():
            input("Press Enter to close.")
        sys.exit(1)
