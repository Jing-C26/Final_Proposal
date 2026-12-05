"""Measure candidate channel counts for a periodic six-neighbor stencil."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from sparse_snapshot_codec import retained_mask


BITS_PER_BYTE = np.array([bin(value).count("1") for value in range(256)], dtype=np.uint8)
COLUMNS = (
    "z", "y", "x", "nz", "ny", "nx", "voxels", "q", "threshold", "block_edge",
    "retained_count", "candidate_count", "candidate_p95", "shared_channels",
    "next_active_count", "new_active_count", "new_outside_candidates", "max_missed_abs_eta",
)


def support(path, grid, q, threshold):
    if path.stat().st_size != 4 * int(np.prod(grid)) * q:
        raise ValueError(f"{path} does not match the float32 grid and channel count")
    field = np.memmap(path, mode="r", dtype="<f4", shape=(*grid, q))
    masks = np.empty((*grid, (q + 7) // 8), dtype=np.uint8)
    for z, plane in enumerate(field):
        if not np.isfinite(plane).all():
            raise ValueError(f"{path} contains non-finite amplitudes")
        masks[z] = np.packbits(retained_mask(plane, threshold), axis=-1, bitorder="little")
    return masks


def stencil_candidates(local):
    candidates = local.copy()
    for axis in range(3):
        for offset in (-1, 1):
            candidates |= np.roll(local, offset, axis=axis)
    return candidates


def counts(masks):
    return BITS_PER_BYTE[masks].sum(axis=-1, dtype=np.uint32)


def percentile95(data):
    values = data.reshape(-1)
    rank = (len(values) * 95 + 99) // 100 - 1
    return np.partition(values, rank)[rank]


def analyze(current, following, grid, q, threshold, block_edges):
    local = support(current, grid, q, threshold)
    candidates = stencil_candidates(local)
    following_support = support(following, grid, q, threshold)
    retained = counts(local)
    work = counts(candidates)
    next_active = counts(following_support)
    new_active = counts(following_support & ~local)
    missed = following_support & ~candidates
    missing = counts(missed)
    max_missed = np.zeros(grid, dtype=np.float32)
    next_field = np.memmap(following, mode="r", dtype="<f4", shape=(*grid, q))
    for z in range(grid[0]):
        if missing[z].any():
            omitted = np.unpackbits(missed[z], axis=-1, count=q, bitorder="little")
            max_missed[z] = np.max(np.abs(next_field[z]), axis=-1,
                                   where=omitted.view(bool), initial=0.0)
    for edge in block_edges:
        limits = [range(0, dimension, edge) for dimension in grid]
        for origin in product(*limits):
            region = tuple(slice(start, min(start + edge, size))
                           for start, size in zip(origin, grid))
            block_work = work[region]
            shared_mask = np.bitwise_or.reduce(candidates[region], axis=(0, 1, 2))
            yield dict(zip(COLUMNS, (
                *origin, *block_work.shape, block_work.size, q, threshold, edge,
                retained[region].sum(), block_work.sum(), percentile95(block_work),
                counts(shared_mask), next_active[region].sum(), new_active[region].sum(),
                missing[region].sum(), max_missed[region].max(),
            )))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("following", type=Path, help="dense field from the immediately following step")
    parser.add_argument("output", type=Path, help="CSV file with per-block measurements")
    parser.add_argument("--grid", nargs=3, type=int, required=True, metavar=("NX", "NY", "NZ"))
    parser.add_argument("--q", type=int, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--block-edges", nargs="+", type=int, default=[8, 16])
    parser.add_argument("--step", type=int, help="simulation step to record for trigger replay")
    parser.add_argument("--seed", type=int, default=1, help="simulation seed to record with --step")
    args = parser.parse_args()
    if min(args.q, *args.grid, *args.block_edges) <= 0:
        parser.error("grid dimensions, Q and block edges must be positive")
    if not np.isfinite(args.threshold) or args.threshold < 0:
        parser.error("threshold must be finite and nonnegative")
    if args.step is not None and args.step < 0:
        parser.error("step must be nonnegative")
    metadata = {} if args.step is None else {
        "grid": "x".join(map(str, args.grid)), "seed": args.seed, "step": args.step,
    }
    blocks = analyze(args.current, args.following, tuple(reversed(args.grid)),
                     args.q, args.threshold, args.block_edges)
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(*metadata, *COLUMNS))
        writer.writeheader()
        writer.writerows({**metadata, **row} for row in blocks)


if __name__ == "__main__":
    main()

