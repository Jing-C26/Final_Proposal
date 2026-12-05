"""Collect run_summary.txt files under results/ and draw the report figures.

Usage (copy results/ back from Euler):  python scripts/plot.py [results]
Writes results/summary.csv and results/figures/*.png.

Throughput metrics:
  ms_per_step     evolution_ms / steps
  mlups           million order-parameter updates per second (nx*ny*nz*q*steps)
  effective_gbs   minimum DRAM traffic per step (read eta + write next: 8 bytes per
                  value with FP32 storage, 4 with FP16) divided by time; comparable
                  against the device peak.
16-bit-storage CUDA runs (fp16, fixed16) get a "_fp16" or "_fixed16" suffix on
their kernel name.
"""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

KERNELS = ["naive", "fused_aos", "fused_soa", "tiled_soa"]
COLOR = {"cpu": "tab:gray", "omp": "tab:brown", "naive": "tab:blue",
         "fused_aos": "tab:orange", "fused_soa": "tab:green", "tiled_soa": "tab:red"}

# Fallback for summaries written before the device fields were recorded: the
# instruction-partition GPU, as reported by cudaGetDeviceProperties on Euler.
EULER_GPU = {"name": "NVIDIA RTX 4000 Ada Generation",
             "total_bytes": 20989804544, "peak_gbs": 360.04}


def read_keys(path):
    """key=value pairs; later keys win, as in phasefield.in."""
    row = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.split("#", 1)[0]
            if "=" in line:
                key, value = line.split("=", 1)
                row[key.strip()] = value.strip()
    return row


def read_summary(path):
    row = read_keys(path)
    inputs = read_keys(path.parent / "phasefield.in")
    cuda = row["backend"] == "cuda"
    nx, ny, nz = (int(v) for v in row["grid"].split("x"))
    q, steps = int(row["q"]), int(row["steps"])
    ms = float(row["evolution_ms"])
    values = nx * ny * nz * q
    kernel = row.get("cuda_kernel", inputs.get("cuda_kernel", "naive"))
    if not cuda:
        kernel = "omp" if row["backend"] == "openmp" else row["backend"]
    storage = row.get("cuda_storage", inputs.get("cuda_storage", "fp32")) if cuda else "fp32"
    if storage != "fp32":
        kernel += "_" + storage
    bytes_per_value = 2 if storage in ("fp16", "fixed16") else 4
    if cuda and "device_allocated_bytes" not in row:
        row["device_name"] = EULER_GPU["name"]
        row["device_total_bytes"] = EULER_GPU["total_bytes"]
        row["device_peak_bandwidth_gbs"] = EULER_GPU["peak_gbs"]
        row["device_allocated_bytes"] = 2 * values * bytes_per_value + (
            nx * ny * nz * 4 if kernel == "naive" else 0)
    out = {
        "group": path.parent.parent.name,  # e.g. size, q, block, threads
        "experiment": path.parent.parent.parent.name,  # e.g. bench_gpu
        "backend": row["backend"],
        "kernel": kernel,
        "storage": storage,
        "threads": int(row.get("threads", 0)),
        "cuda_threads": int(row.get("cuda_threads", inputs.get("cuda_threads", 256)))
        if cuda else 0,
        "n": nx,
        "q": q,
        "steps": steps,
        "values": values,
        "evolution_ms": ms,
        "ms_per_step": ms / steps if steps else 0.0,
        "mlups": values * steps / ms / 1e3 if ms else 0.0,
        "effective_gbs": 2.0 * bytes_per_value * values * steps / ms / 1e6 if ms else 0.0,
        "device_name": row.get("device_name", ""),
        "device_allocated_bytes": int(row.get("device_allocated_bytes", 0)),
        "device_total_bytes": int(row.get("device_total_bytes", 0)),
        "peak_gbs": float(row.get("device_peak_bandwidth_gbs", 0)),
    }
    return out


def medians(rows, key_fields):
    """Median of the timing columns over repetitions sharing key_fields."""
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in key_fields)].append(r)
    result = []
    for members in groups.values():
        m = dict(members[0])
        for col in ("evolution_ms", "ms_per_step", "mlups", "effective_gbs"):
            m[col] = statistics.median(r[col] for r in members)
        m["reps"] = len(members)
        result.append(m)
    return result


def select(rows, **conditions):
    return [r for r in rows if all(r[k] == v for k, v in conditions.items())]


def save(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.png", dpi=160)
    plt.close(fig)
    print("wrote", out_dir / f"{name}.png")


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    raw = [read_summary(p) for p in sorted(root.rglob("run_summary.txt"))]
    if not raw:
        sys.exit(f"no run_summary.txt under {root}")
    keys = ["experiment", "group", "kernel", "threads", "cuda_threads", "n", "q"]
    rows = medians(raw, keys)
    rows.sort(key=lambda r: [r[k] for k in keys])

    with open(root / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("wrote", root / "summary.csv")

    out_dir = root / "figures"
    out_dir.mkdir(exist_ok=True)
    gpu = [r for r in rows if r["experiment"] == "bench_gpu"]
    cpu = [r for r in rows if r["experiment"] == "bench_cpu"]
    device = next((r["device_name"] for r in gpu if r["device_name"]), "GPU")
    peak = max((r["peak_gbs"] for r in gpu), default=0.0)

    # 1. Time per step vs grid size, every backend.
    size_rows = select(gpu, group="size") + select(cpu, group="size")
    if size_rows:
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        for k in ["cpu", "omp"] + KERNELS:
            pts = sorted((r["n"], r["ms_per_step"]) for r in size_rows if r["kernel"] == k)
            if pts:
                ax.plot(*zip(*pts), marker="o", label=k, color=COLOR[k])
        ax.set(xscale="log", yscale="log", xlabel="grid edge N (N^3 cells, Q = 20)",
               ylabel="time per step (ms)", title=f"Time per step ({device})")
        ax.legend()
        ax.grid(True, which="both", alpha=0.3)
        save(fig, out_dir, "time_vs_size")

        # 2. Speedup over the serial CPU at matching N.
        serial = {r["n"]: r["ms_per_step"] for r in size_rows if r["kernel"] == "cpu"}
        if serial:
            fig, ax = plt.subplots(figsize=(6.4, 4.4))
            for k in ["omp"] + KERNELS:
                pts = sorted((r["n"], serial[r["n"]] / r["ms_per_step"])
                             for r in size_rows if r["kernel"] == k and r["n"] in serial)
                if pts:
                    ax.plot(*zip(*pts), marker="o", label=k, color=COLOR[k])
            ax.set(yscale="log", xlabel="grid edge N (Q = 20)",
                   ylabel="speedup over serial CPU", title="Speedup vs serial CPU")
            ax.legend()
            ax.grid(True, which="both", alpha=0.3)
            save(fig, out_dir, "speedup_vs_size")

    # 3. Effective bandwidth vs grid size against the device peak.
    rows_bw = select(gpu, group="size")
    if rows_bw:
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        for k in KERNELS:
            pts = sorted((r["n"], r["effective_gbs"]) for r in rows_bw if r["kernel"] == k)
            if pts:
                ax.plot(*zip(*pts), marker="o", label=k, color=COLOR[k])
        if peak:
            ax.axhline(peak, color="black", linestyle="--", label=f"peak {peak:.0f} GB/s")
        ax.set(xlabel="grid edge N (Q = 20)", ylabel="effective bandwidth (GB/s)",
               title="Effective DRAM bandwidth (8 bytes per value per step)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        save(fig, out_dir, "bandwidth_vs_size")

    # 4. Time per step vs Q, and 5. vs threads per block.
    for group, field, xlabel, name in [
        ("q", "q", "orientations Q (128^3 grid)", "time_vs_q"),
        ("block", "cuda_threads", "threads per block (128^3, Q = 20)", "time_vs_block"),
    ]:
        sel = select(gpu, group=group)
        if not sel:
            continue
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        for k in KERNELS:
            pts = sorted((r[field], r["ms_per_step"]) for r in sel if r["kernel"] == k)
            if pts:
                ax.plot(*zip(*pts), marker="o", label=k, color=COLOR[k])
        ax.set(xlabel=xlabel, ylabel="time per step (ms)")
        if group == "block":
            ax.set_xscale("log", base=2)
        ax.legend()
        ax.grid(True, alpha=0.3)
        save(fig, out_dir, name)

    # 6. OpenMP strong scaling.
    sel = sorted(select(cpu, group="threads"), key=lambda r: r["threads"])
    if sel:
        base = sel[0]["ms_per_step"] if sel[0]["threads"] == 1 else None
        if base:
            fig, ax = plt.subplots(figsize=(6.4, 4.4))
            t = [r["threads"] for r in sel]
            ax.plot(t, [base / r["ms_per_step"] for r in sel], marker="o", label="measured")
            ax.plot(t, t, linestyle="--", color="gray", label="ideal")
            ax.set(xlabel="OpenMP threads", ylabel="speedup over 1 thread",
                   title="OpenMP strong scaling (128^3, Q = 20)")
            ax.legend()
            ax.grid(True, alpha=0.3)
            save(fig, out_dir, "omp_scaling")

    # 7. Device memory needed vs N, with capacity and measured largest runs.
    mem = [r for r in raw if r["experiment"] == "memlimit"]
    capacity = max((r["device_total_bytes"] for r in raw), default=0)
    if capacity:
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        ns = list(range(64, 769, 16))
        for q in (10, 20, 40):
            ax.plot(ns, [2 * n**3 * q * 4 / 1e9 for n in ns], label=f"model, Q = {q}")
        ax.axhline(capacity / 1e9, color="black", linestyle="--",
                   label=f"{device} {capacity / 1e9:.1f} GB")
        ok = sorted((r["n"], r["device_allocated_bytes"] / 1e9) for r in mem
                    if r["group"] == "n" and r["kernel"] == "fused_soa")
        if ok:
            ax.plot(*zip(*ok), "o", color="tab:red", label="measured runs (fused_soa)")
        ax.set(xlabel="grid edge N", ylabel="device memory (GB)",
               title="Field memory: 2 * N^3 * Q * 4 bytes")
        ax.legend()
        ax.grid(True, alpha=0.3)
        save(fig, out_dir, "memory_vs_size")

    # 8. CPU/GPU difference over time.
    err_csv = root / "error" / "error.csv"
    if err_csv.exists():
        series = defaultdict(list)
        with open(err_csv) as f:
            for r in csv.DictReader(f):
                if r["max_abs_diff"]:
                    series[r["kernel"]].append((int(r["step"]), float(r["max_abs_diff"]),
                                                float(r["rms_diff"])))
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        for k, pts in series.items():
            pts.sort()
            steps = [p[0] for p in pts]
            ax.plot(steps, [max(p[1], 1e-12) for p in pts], marker=".", label=f"{k} max", color=COLOR[k])
            ax.plot(steps, [max(p[2], 1e-12) for p in pts], linestyle="--",
                    label=f"{k} RMS", color=COLOR[k])
        ax.set(yscale="log", xlabel="time step", ylabel="|CUDA - CPU|",
               title="CPU/GPU field difference over time (48^3, Q = 20)")
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.3)
        save(fig, out_dir, "error_vs_step")

    # 9. 16-bit vs FP32 storage: time per step and speedup over FP32.
    STORAGE_STYLE = {"fp16": ("s", "--"), "fixed16": ("^", ":")}
    storage_rows = select([r for r in rows if r["experiment"] == "storage"], group="size")
    if storage_rows:
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
        for k in ["naive", "fused_soa", "block_fused_soa"]:
            color = COLOR.get(k, "tab:purple")
            fp32_pts = {r["n"]: r["ms_per_step"] for r in storage_rows if r["kernel"] == k}
            if fp32_pts:
                ax.plot(*zip(*sorted(fp32_pts.items())), marker="o", color=color, label=f"{k} fp32")
            for s, (marker, line) in STORAGE_STYLE.items():
                pts = {r["n"]: r["ms_per_step"] for r in storage_rows if r["kernel"] == f"{k}_{s}"}
                if pts:
                    ax.plot(*zip(*sorted(pts.items())), marker=marker, linestyle=line,
                            color=color, label=f"{k} {s}")
                common = sorted(set(fp32_pts) & set(pts))
                if common:
                    ax2.plot(common, [fp32_pts[n] / pts[n] for n in common], marker=marker,
                             linestyle=line, color=color, label=f"{k} {s}")
        ax.set(xscale="log", yscale="log", xlabel="grid edge N (Q = 20)",
               ylabel="time per step (ms)", title="FP32 vs 16-bit storage")
        ax2.axhline(2.0, color="gray", linestyle=":", label="2x (bytes halved)")
        ax2.set(xlabel="grid edge N (Q = 20)", ylabel="FP32 time / 16-bit time",
                title="Speedup from 16-bit storage")
        ax2.set_ylim(bottom=0)
        for a in (ax, ax2):
            a.legend(fontsize=8)
            a.grid(True, which="both", alpha=0.3)
        save(fig, out_dir, "storage_speedup")

    # 10. Storage accuracy: difference from the CPU, and mean_phi over a long run.
    STORAGE_COLOR = {"fp32": "tab:green", "fp16": "tab:purple", "fixed16": "tab:orange"}
    err_csv = root / "storage" / "error.csv"
    long_dir = root / "storage" / "long"
    if err_csv.exists() or long_dir.exists():
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
        if err_csv.exists():
            series = defaultdict(list)
            with open(err_csv) as f:
                for r in csv.DictReader(f):
                    if r["max_abs_diff"]:
                        series[r["storage"]].append((int(r["step"]), float(r["max_abs_diff"]),
                                                     float(r["rms_diff"])))
            for s, pts in series.items():
                pts.sort()
                steps = [p[0] for p in pts]
                color = STORAGE_COLOR.get(s, "tab:gray")
                ax.plot(steps, [max(p[1], 1e-12) for p in pts], marker=".", color=color,
                        label=f"{s} max")
                ax.plot(steps, [max(p[2], 1e-12) for p in pts], linestyle="--", color=color,
                        label=f"{s} RMS")
            ax.set(yscale="log", xlabel="time step", ylabel="|CUDA - CPU|",
                   title="Difference from serial CPU (48^3, Q = 20)")
            ax.legend(fontsize=8)
            ax.grid(True, which="both", alpha=0.3)
        for s, color in STORAGE_COLOR.items():
            path = long_dir / s / "snapshots.csv"
            if path.exists():
                with open(path) as f:
                    pts = [(int(r["step"]), float(r["mean_phi"])) for r in csv.DictReader(f)]
                ax2.plot(*zip(*pts), color=color, label=s)
        ax2.set(xlabel="time step", ylabel="mean phi = mean of sum(eta^2)",
                title="Coarsening over 20000 steps (64^3, Q = 20)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        save(fig, out_dir, "storage_accuracy")


if __name__ == "__main__":
    main()
