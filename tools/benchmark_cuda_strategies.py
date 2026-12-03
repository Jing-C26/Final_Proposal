"""Sweep independent CUDA layout, update, and block-size settings."""

import argparse
import csv
from itertools import product
import os
from pathlib import Path
import subprocess
import tempfile

from benchmark_phasefield import TIMINGS, write_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--n", nargs="+", type=int, default=[128])
    parser.add_argument("--q", nargs="+", type=int, default=[20])
    parser.add_argument("--layouts", nargs="+", choices=("aos", "soa"), default=["aos", "soa"])
    updates = ("two_pass", "block_fused", "cell_fused", "tiled")
    parser.add_argument("--updates", nargs="+", choices=updates, default=updates)
    parser.add_argument("--threads", nargs="+", type=int, default=[256])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--snapshot-interval", type=int, default=0)
    parser.add_argument("--snapshot-fields", action="store_true")
    parser.add_argument("--skip-final-field", action="store_true")
    args = parser.parse_args()
    if min(*args.n, *args.q, args.steps, args.repeats) <= 0 or args.snapshot_interval < 0:
        parser.error("grid, Q, steps, and repeats must be positive and interval nonnegative")
    if any(t < 32 or t > 1024 or t % 32 for t in args.threads):
        parser.error("thread counts must be multiples of 32 from 32 to 1024")

    combinations = [(n, q, layout, update, threads) for n, q, layout, update, threads in
                    product(args.n, args.q, args.layouts, args.updates, args.threads)
                    if update != "block_fused" or q <= threads]
    if not combinations:
        parser.error("no valid strategy combination")
    solver = args.build.resolve() / ("phasefield_cuda.exe" if os.name == "nt" else "phasefield_cuda")
    with args.csv_path.open("x", newline="") as stream:
        columns = ["n", "q", "steps", "repeat", "cuda_layout", "cuda_update", "cuda_threads",
                   "snapshot_interval", "snapshot_fields", "write_field", "device_name",
                   "device_allocated_bytes", *TIMINGS, "snapshot_ms"]
        results = csv.DictWriter(stream, fieldnames=columns)
        results.writeheader()
        for rep in range(args.repeats):
            for n, q, layout, update, threads in combinations if rep % 2 == 0 else reversed(combinations):
                with tempfile.TemporaryDirectory(prefix="phasefield-sweep-",
                                                 dir=args.csv_path.parent) as directory:
                    case = Path(directory)
                    input_path = case / "phasefield.in"
                    write_input(input_path, n, q, args.steps, args.snapshot_interval)
                    settings = input_path.read_text().replace(
                        "snapshot_fields = false", f"snapshot_fields = {str(args.snapshot_fields).lower()}")
                    if q > 128:
                        settings = settings.replace("snapshot_orientations = true", "snapshot_orientations = false")
                    with input_path.open("w") as input_file:
                        input_file.write(settings + f"\nwrite_field = {str(not args.skip_final_field).lower()}\n"
                                         f"cuda_layout = {layout}\ncuda_update = {update}\n"
                                         f"cuda_threads = {threads}\n")
                    subprocess.run([solver], cwd=case, check=True, stdout=subprocess.DEVNULL)
                    summary = dict(line.split("=", 1) for line in
                                   (case / "output/run_summary.txt").read_text().splitlines())
                summary.update(n=n, q=q, repeat=rep+1)
                results.writerow({key: summary.get(key, "") for key in columns})
                stream.flush()


if __name__ == "__main__":
    main()
