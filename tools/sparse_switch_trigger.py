"""Replay a proposed tile-level switch from dense to sparse CUDA storage."""

import argparse
import csv
from dataclasses import dataclass
from itertools import groupby
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class Trigger:
    enter_work: float = 0.25
    exit_work: float = 0.40
    enter_storage: float = 0.70
    exit_storage: float = 0.85
    confirmations: int = 2


OUTPUT = (
    "grid", "q", "seed", "threshold", "block_edge", "z", "y", "x", "step",
    "candidate_p95_fraction", "estimated_csr_pair_bytes", "dense_pair_bytes",
    "estimated_storage_fraction", "entry_eligible", "entry_streak", "decision", "transition",
)


def block_key(row):
    grid = row.get("grid") or "x".join([str(row["n"])] * 3)
    return (grid, int(row["q"]), int(row["seed"]), float(row["threshold"]),
            *(int(row[k]) for k in ("block_edge", "z", "y", "x")))


def workload(row):
    q, voxels, retained, candidates, p95 = (
        int(row[k]) for k in ("q", "voxels", "retained_count", "candidate_count", "candidate_p95")
    )
    if q <= 0 or voxels <= 0 or not (0 <= retained <= candidates <= q * voxels and 0 <= p95 <= q):
        raise ValueError("invalid block workload")
    index_bytes = next(width for width in (1, 2, 4, 8) if q - 1 < (1 << (width * 8)))
    offset_bytes = 4 if candidates <= (1 << 32) - 1 else 8
    # Double buffering: current retained values and capacity for all next-step candidates.
    csr = (retained + candidates) * (4 + index_bytes) + 2 * (voxels + 1) * offset_bytes
    dense = 8 * q * voxels
    return p95 / q, csr, dense


def decisions(rows, trigger):
    ordered = sorted(rows, key=lambda row: (block_key(row), int(row["step"])))
    for key, series in groupby(ordered, key=block_key):
        previous_step = -1
        streak = 0
        mode = "dense"
        for row in series:
            step = int(row["step"])
            if step <= previous_step:
                raise ValueError(f"duplicate or invalid sampled step {step} for block {key}")
            previous_step = step
            work, csr, dense = workload(row)
            storage = csr / dense
            eligible = work <= trigger.enter_work and storage <= trigger.enter_storage
            transition = ""
            if mode == "sparse":
                if work >= trigger.exit_work or storage >= trigger.exit_storage:
                    mode = "dense"
                    transition = "exit_sparse"
                streak = 0
            else:
                streak = streak + 1 if eligible else 0
                if streak >= trigger.confirmations:
                    mode = "sparse"
                    transition = "enter_sparse"
            yield dict(zip(OUTPUT, (*key, step, work, csr, dense, storage,
                                    int(eligible), streak, mode, transition)))


def main():
    defaults = Trigger()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="CSV of recommendations by tile and sampled step")
    parser.add_argument("reports", type=Path, nargs="+", help="per-block CSVs with step and seed")
    parser.add_argument("--enter-work", type=float, default=defaults.enter_work)
    parser.add_argument("--exit-work", type=float, default=defaults.exit_work)
    parser.add_argument("--enter-storage", type=float, default=defaults.enter_storage)
    parser.add_argument("--exit-storage", type=float, default=defaults.exit_storage)
    parser.add_argument("--confirmations", type=int, default=defaults.confirmations)
    args = parser.parse_args()
    for entry, exit_cutoff in (
            (args.enter_work, args.exit_work), (args.enter_storage, args.exit_storage)):
        if not (isfinite(entry) and isfinite(exit_cutoff) and 0 < entry < exit_cutoff <= 1):
            parser.error("cutoffs must satisfy 0 < entry < exit <= 1")
    if args.confirmations < 1:
        parser.error("confirmations must be positive")
    trigger = Trigger(args.enter_work, args.exit_work, args.enter_storage,
                      args.exit_storage, args.confirmations)
    try:
        rows = []
        for report in args.reports:
            with report.open(newline="") as source:
                rows.extend(csv.DictReader(source))
        if not rows:
            raise ValueError("no sampled blocks found")
        result = list(decisions(rows, trigger))
        with args.output.open("x", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=OUTPUT)
            writer.writeheader()
            writer.writerows(result)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()

