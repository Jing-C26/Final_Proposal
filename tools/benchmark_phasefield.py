"""Measure serial, OpenMP, and CUDA on the same inputs and keep raw timings."""

import argparse
import csv
import os
from pathlib import Path
import subprocess
import tempfile


CASES = [(32, 8), (64, 8), (64, 20), (128, 20), (128, 40)]
TIMINGS = ["init_ms", "device_setup_ms", "h2d_ms", "evolution_ms", "d2h_ms",
           "analysis_ms", "output_ms", "total_ms"]


def write_input(path, n, q, steps, interval=0):
    path.write_text(f"""[Grid]
nx = {n}
ny = {n}
nz = {n}
q = {q}

[Run]
steps = {steps}
seed = 1

[Model]
alpha = 1.0
beta = 1.0
gamma = 1.0
kappa = 2.0
mobility = 1.0
dx = 2.0
dt = 0.1

[Output]
output_dir = output
snapshot_interval = {interval}
snapshot_fields = false
snapshot_orientations = true
orientation_min_eta = 0.55
""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.repeats, args.steps, args.threads) <= 0:
        parser.error("repeats, steps, and threads must be positive")
    build = args.build.resolve()
    suffix = ".exe" if os.name == "nt" else ""
    env = {**os.environ, "OMP_NUM_THREADS": str(args.threads)}
    with args.csv_path.open("x", newline="") as stream:
        fields = ["n", "q", "steps", "repeat", "backend", "threads", *TIMINGS]
        rows = csv.DictWriter(stream, fieldnames=fields)
        rows.writeheader()
        for n, q in CASES:
            for repetition in range(args.repeats):
                order = ("cpu", "omp", "cuda") if repetition % 2 == 0 else ("cuda", "omp", "cpu")
                for backend in order:
                    with tempfile.TemporaryDirectory(prefix="phasefield-benchmark-",
                                                     dir=args.csv_path.parent) as temp:
                        directory = Path(temp)
                        write_input(directory / "phasefield.in", n, q, args.steps)
                        subprocess.run([build / f"phasefield_{backend}{suffix}"],
                                       cwd=directory, env=env, check=True, stdout=subprocess.DEVNULL)
                        summary = dict(line.split("=", 1) for line in (
                            directory / "output/run_summary.txt").read_text().splitlines())
                    rows.writerow({"n": n, "q": q, "steps": args.steps, "repeat": repetition + 1,
                                   "backend": backend, "threads": summary.get("threads", ""),
                                   **{name: summary.get(name, "") for name in TIMINGS}})
                    stream.flush()


if __name__ == "__main__":
    main()
