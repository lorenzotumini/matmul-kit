"""Explore a single matmul-kit run. Launch with: streamlit run dashboard.py"""
import json
import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
COLORS = {"CPU": "#277b68", "Intel OpenCL": "#5c64b8", "NVIDIA CUDA": "#d2793e"}
LIBRARIES = {"cpu": "OpenBLAS", "intel": "CLBlast", "nvidia": "cuBLAS"}
LABELS = {
    "dot": "Dot product", "rows": "Row sweep", "blocked": "Cache blocks",
    "packed": "Packed B panel", "sse": "SSE · 4 lanes", "avx": "AVX/FMA · 8 lanes",
    "avx512": "AVX-512/FMA · 16 lanes", "register_avx": "Register tile · 4 × 16",
    "threads": "Four workers", "openmp": "OpenMP rows", "direct": "One output / thread",
    "tile": "Shared tile", "register_tile": "Register tile · 2 × 2",
    "coalesced": "Coalesced stores", "prefetch": "Prefetch next tile", "combined": "Combined",
}
DESCRIPTIONS = {
    "dot": "One dot product per output", "rows": "Walk rows of B", "blocked": "Reuse cache-sized blocks",
    "packed": "Pack panels of B", "sse": "Four SIMD lanes", "avx": "Eight SIMD lanes and FMA",
    "avx512": "Sixteen SIMD lanes and FMA", "register_avx": "Keep output sums in registers",
    "threads": "Divide rows among four workers", "openmp": "Distribute rows with OpenMP",
    "direct": "One output per GPU thread", "tile": "Share input tiles between threads",
    "register_tile": "Multiple outputs per thread", "coalesced": "Neighboring threads write neighboring columns",
    "prefetch": "Fetch the next tile early", "combined": "Choose a strategy for the shape", "blas": "Device library",
}


def load_devices(raw):
    data = json.loads(raw)
    if isinstance(data, dict):
        if data.get("version") != 1:
            raise ValueError("Unsupported results format version.")
        data = data.get("devices")
    if not isinstance(data, list) or not data:
        raise ValueError("Results must contain a non-empty devices list.")
    for device in data:
        if not isinstance(device, dict) or not isinstance(device.get("rows"), list) or not all(k in device for k in ("key", "label")):
            raise ValueError("A device is missing its key, label, or rows.")
        for row in device["rows"]:
            if not isinstance(row, dict) or not all(k in row for k in ("method", "m", "n", "k", "ms")):
                raise ValueError("A measurement is missing required fields.")
            if any(not isinstance(row[k], int) or isinstance(row[k], bool) or row[k] <= 0 for k in ("m", "n", "k")):
                raise ValueError("Matrix dimensions must be positive integers.")
            for key in ("ms", "compute_ms"):
                value = row.get(key)
                if key == "compute_ms" and value is None:
                    continue
                if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                    raise ValueError("Timings must be finite positive numbers.")
    if not any(d["rows"] for d in data):
        raise ValueError("This run contains no measurements.")
    return data


def shape_label(shape):
    m, n, k = shape
    return f"{m} × {n} × {k} (square)" if m == n == k else f"{m} × {n} × {k} (rectangular)"


def frame_for(devices):
    rows = []
    for device in devices:
        for row in device["rows"]:
            method = row["method"]
            rows.append({**row, "compute_ms": row.get("compute_ms"), "device": device["label"], "device_key": device["key"],
                         "technique": LIBRARIES.get(device["key"], "BLAS") if method == "blas" else LABELS.get(method, method),
                         "description": DESCRIPTIONS.get(method, ""),
                         "shape": shape_label((row["m"], row["n"], row["k"])),
                         "gflops": 2 * row["m"] * row["n"] * row["k"] / (row["ms"] * 1e6),
                         "compute_gflops": (2 * row["m"] * row["n"] * row["k"] / (row["compute_ms"] * 1e6)
                                            if row.get("compute_ms") else None)})
    return pd.DataFrame(rows)


def technique_charts(data, devices, metric, key):
    """Show one labeled bar chart per device for the chosen measurement."""
    field = "display_rate" if metric == "GFLOP/s" else "display_ms"
    higher = metric == "GFLOP/s"
    active = [d for d in devices if not data[data.device_key == d["key"]].empty]
    for col, device in zip(st.columns(max(1, len(active))), active):
        part = data[data.device_key == device["key"]].copy()
        part["value_label"] = part[field].map(lambda value: f"{value:.3g}")
        label = device["label"] + (" · full call" if key == "compute" and device["key"] == "cpu" else "")
        with col:
            st.markdown(f"**{label}**")
            base = alt.Chart(part).encode(
                y=alt.Y("technique:N", sort=alt.SortField(field=field, order="descending" if higher else "ascending"), title=None, axis=alt.Axis(labelLimit=180, labelOverlap=False)),
                x=alt.X(f"{field}:Q", title=f"{metric} · {'higher' if higher else 'lower'} is better", scale=alt.Scale(domain=[0, float(part[field].max()) * 1.35])),
                tooltip=["technique", "description", alt.Tooltip("display_ms:Q", title="Median (ms)", format=".4g"), alt.Tooltip("display_rate:Q", title="GFLOP/s", format=".4g")])
            chart = base.mark_bar(size=15, color=COLORS.get(device["label"], "#607a8b")) + base.mark_text(align="left", dx=5, fontSize=12, fontWeight="bold", color="#858585").encode(text="value_label:N")
            st.altair_chart(chart.properties(height=max(200, len(part) * 36)), width="stretch")


def library_comparisons(data, devices):
    comparisons = []
    for device in devices:
        part = data[data.device_key == device["key"]]
        combined, library = part[part.method == "combined"], part[part.method == "blas"]
        if not combined.empty and not library.empty:
            comparisons.append((device, combined.iloc[0].display_ms / library.iloc[0].display_ms))
    if comparisons:
        st.subheader("Combined kernels and libraries")
        st.write("This compares the kit’s combined kernel with the BLAS library on the same device and workload. The value is the combined kernel’s time divided by the library’s time: 2× means the library took half as long, while 0.5× means it took twice as long. Each comparison uses the timing scope of the current tab.")
        for col, (device, speedup) in zip(st.columns(len(comparisons)), comparisons):
            col.metric(f"{device['label']} · {LIBRARIES.get(device['key'], 'BLAS')}", f"{speedup:.2f}×")


def main():
    st.set_page_config(page_title="Matmul · Performance dashboard", page_icon="▦", layout="wide")
    st.title("Matrix multiplication")
    st.sidebar.header("Run details")
    uploaded = st.sidebar.file_uploader("Open results JSON", type="json", help="Select a results file from this or another machine.")
    try:
        local = ROOT / "report.json"
        if uploaded is not None:
            devices, source = load_devices(uploaded.getvalue()), uploaded.name
        elif local.is_file():
            devices, source = load_devices(local.read_text(encoding="utf-8")), local.name
        else:
            devices, source = load_devices((ROOT / "example.json").read_text(encoding="utf-8")), "example laptop run"
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.error(f"Could not load results: {error}")
        st.stop()

    df = frame_for(devices)
    st.sidebar.caption(f"Showing: {source}")
    with st.sidebar.expander("Hardware and run details"):
        for device in devices:
            st.markdown(f"**{device['label']}**")
            st.write(device.get("name") or "Unavailable")
            if device.get("skip"):
                st.warning(device["skip"])
            for note in device.get("notes", []):
                st.caption(note)

    shapes = sorted({(int(r.m), int(r.n), int(r.k)) for r in df.itertuples()}, key=lambda s: (s[0] * s[1] * s[2], s))
    default = shapes.index((256, 256, 256)) if (256, 256, 256) in shapes else 0
    shape = st.selectbox("Workload · M × N × K", shapes, index=default, format_func=shape_label)
    selected = df[(df.m == shape[0]) & (df.n == shape[1]) & (df.k == shape[2])].copy()
    st.caption(f"A: {shape[0]} × {shape[2]} · B: {shape[2]} × {shape[1]} · median of five calls after warmup")

    compute_tab, full_tab, data_tab = st.tabs(["Compute comparison", "Full call & overhead", "All data"])
    with compute_tab:
        st.subheader("Technique performance")
        st.write("Compare how quickly the available techniques perform the selected multiplication. GPU results use device events around the operation, including library preprocessing and postprocessing but excluding allocation and data transfers. CPU results use full-call timing because no separate CPU compute timing is recorded, so the timing scopes are not identical. Use this view to explore device-side performance; use the full-call tab to see the time to return the result.")
        compute = selected[(selected.device_key == "cpu") | selected.compute_ms.notna()].copy()
        compute["display_ms"] = compute["compute_ms"].where(compute.device_key != "cpu", compute.ms)
        compute["display_rate"] = compute["compute_gflops"].where(compute.device_key != "cpu", compute.gflops)
        if not compute.empty:
            metric = st.radio("Show", ["GFLOP/s", "Milliseconds"], horizontal=True, key="compute_metric")
            st.caption("GFLOP/s estimates arithmetic throughput as 2 × M × N × K divided by the median time; higher is better. Milliseconds show the time for one call; lower is better. Each device has its own chart scale, so compare printed values across devices.")
            technique_charts(compute, devices, metric, "compute")
            library_comparisons(compute, devices)
            st.subheader("Scaling across square workloads")
            st.write("Each point shows the shortest measured time on a device for a square workload, helping reveal how performance changes as the matrices grow. The fastest technique may differ between points; hover to see which one produced each result. GPU points use device-compute time and CPU points use full-call time. Lower is faster, and the logarithmic vertical axis represents ratios rather than equal time differences.")
            scaling = df[((df.device_key == "cpu") | df.compute_ms.notna()) & (df.m == df.n) & (df.n == df.k)].copy()
            scaling["display_ms"] = scaling.compute_ms.where(scaling.device_key != "cpu", scaling.ms)
            if not scaling.empty:
                fastest = scaling.loc[scaling.groupby(["device_key", "m"])["display_ms"].idxmin()].sort_values("m")
                chart = alt.Chart(fastest).mark_line(point=True, strokeWidth=3).encode(
                    x=alt.X("m:Q", title="Square matrix side", axis=alt.Axis(values=sorted(scaling.m.unique().tolist()), format="d")),
                    y=alt.Y("display_ms:Q", title="Median time · ms (log scale)", scale=alt.Scale(type="log")),
                    color=alt.Color("device:N", title="Device", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values()))),
                    tooltip=["device", "technique", alt.Tooltip("m:Q", title="Side"), alt.Tooltip("display_ms:Q", title="Median (ms)", format=".4g")])
                st.altair_chart(chart.properties(height=260), width="stretch")
        else:
            st.info("No CPU or GPU compute measurements are available for this workload.")

    with full_tab:
        st.subheader("End-to-end performance")
        st.write("Full-call timing measures how long the caller waits for the completed result, making it useful for comparing the practical cost of running a technique. GPU calls include memory allocation, transfers, execution, readback and cleanup; CPU calls include their own call overhead. Context creation and kernel compilation happen before sampling, so they are not included. Lower milliseconds mean a faster completed call; higher full-call GFLOP/s means more arithmetic work per second over that same interval.")
        full = selected.copy()
        full["display_ms"], full["display_rate"] = full.ms, full.gflops
        if not full.empty:
            metric = st.radio("Show", ["Milliseconds", "GFLOP/s"], horizontal=True, key="full_metric")
            st.caption("Each device has its own chart scale; compare printed values across devices.")
            technique_charts(full, devices, metric, "full")
            library_comparisons(full, devices)
        st.subheader("GPU full call compared with device compute")
        st.write("These ratios show how much longer the completed GPU call takes than the device operation for the same technique and workload. Each bar divides the full-call median by the device-compute median: 3× means the full call took three times as long. Larger ratios indicate that more time is spent outside the measured device operation. The medians are calculated independently, and the gap includes more than transfers, so it is not an exact transfer-time measurement.")
        gpu = selected[(selected.device_key != "cpu") & selected.compute_ms.notna()].copy()
        if gpu.empty:
            st.info("No GPU compute measurements are available for this workload.")
        else:
            gpu["ratio"] = gpu.ms / gpu.compute_ms
            gpu["ratio_label"] = gpu.ratio.map(lambda n: f"{n:.2f}×")
            for col, device in zip(st.columns(len(gpu.device_key.unique())), [d for d in devices if d["key"] in set(gpu.device_key)]):
                part = gpu[gpu.device_key == device["key"]]
                with col:
                    st.markdown(f"**{device['label']}**")
                    base = alt.Chart(part).encode(y=alt.Y("technique:N", sort=alt.SortField(field="ratio", order="descending"), title=None, axis=alt.Axis(labelLimit=180, labelOverlap=False)),
                        x=alt.X("ratio:Q", title="Full call ÷ device compute", scale=alt.Scale(domain=[0, float(part.ratio.max()) * 1.3])),
                        tooltip=["technique", alt.Tooltip("ms:Q", title="Full call (ms)", format=".4g"), alt.Tooltip("compute_ms:Q", title="Device compute (ms)", format=".4g"), alt.Tooltip("ratio:Q", title="Ratio", format=".3g")])
                    chart = base.mark_bar(size=15, color=COLORS.get(device["label"], "#607a8b")) + base.mark_text(align="left", dx=5, fontSize=12, fontWeight="bold", color="#858585").encode(text="ratio_label:N")
                    st.altair_chart(chart.properties(height=max(200, len(part) * 36)), width="stretch")

    with data_tab:
        st.subheader("All measurements")
        st.write("The table lists every recorded workload and technique, including the exact median times used by the charts. GFLOP/s estimates arithmetic throughput from each median; GPU compute and full-call values use different timing scopes. A blank compute value means it was not measured, as with CPU results.")
        table = df[["device", "shape", "technique", "ms", "compute_ms", "gflops", "compute_gflops"]].rename(columns={"device": "Device", "shape": "M × N × K", "technique": "Technique", "ms": "Full call (ms)", "compute_ms": "GPU compute (ms)", "gflops": "Full call GFLOP/s", "compute_gflops": "GPU compute GFLOP/s"})
        st.dataframe(table, hide_index=True, width="stretch", column_config={"Full call GFLOP/s": st.column_config.NumberColumn(format="%.3f"), "GPU compute GFLOP/s": st.column_config.NumberColumn(format="%.3f")})
        st.caption("Every reported output was checked against a double-precision reference. A validation failure stops the worker. Individual samples are not retained.")


if __name__ == "__main__":
    main()
