"""Compare CSR and packed-bitmask storage for cell-major float32 snapshots."""

import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np


from sparse_snapshot_codec import decode, encode


def benchmark(field, threshold, chunk_cells, repeats):
    timings = {layout: ([], []) for layout in ("csr", "bitmask")}
    for repeat in range(repeats):
        layouts = list(timings)
        if repeat % 2:
            layouts.reverse()
        for layout in layouts:
            encode_seconds = decode_seconds = 0.0
            for start in range(0, len(field), chunk_cells):
                chunk = field[start:start + chunk_cells]
                begin = perf_counter()
                encoded = encode(chunk, threshold, layout)
                middle = perf_counter()
                restored = decode(encoded, field.shape[1], layout)
                finish = perf_counter()
                encode_seconds += middle - begin
                decode_seconds += finish - middle
                del encoded, restored
            timings[layout][0].append(encode_seconds * 1000)
            timings[layout][1].append(decode_seconds * 1000)
    return {f"{layout}_{operation}_ms": median(samples)
            for layout, phases in timings.items()
            for operation, samples in zip(("encode", "decode"), phases)}


def dominant_channels(field, minimum):
    tags = field.argmax(axis=1)
    amplitudes = field[np.arange(len(field)), tags]
    return np.where(amplitudes >= minimum, tags, -1)


def evaluate(field, threshold, orientation_min_eta, chunk_cells):
    cells, q = field.shape
    csr_payload = bitmask_payload = 0
    histogram = np.zeros(q + 1, dtype=np.int64)
    error_sq = field_sq = max_error = 0.0
    changed_tags = 0
    for start in range(0, cells, chunk_cells):
        chunk = field[start:start + chunk_cells]
        if not np.isfinite(chunk).all():
            raise ValueError("a phase-field snapshot contains a non-finite value")
        csr = encode(chunk, threshold, "csr")
        bitmask = encode(chunk, threshold, "bitmask")
        restored = decode(csr, q, "csr")
        mask_restored = decode(bitmask, q, "bitmask")
        if not np.array_equal(restored.view("<u4"), mask_restored.view("<u4")):
            raise RuntimeError("CSR and bitmask rounds restored different bits")
        histogram += np.bincount(np.diff(csr[0]).astype(np.intp), minlength=q + 1)
        csr_payload += csr[1].nbytes + csr[2].nbytes
        bitmask_payload += bitmask[1].nbytes + bitmask[2].nbytes
        del csr, bitmask, mask_restored
        if threshold == 0 and not np.array_equal(chunk.view("<u4"), restored.view("<u4")):
            raise RuntimeError("lossless round trip did not preserve the input bits")
        original = chunk.astype(np.float64)
        error = original - restored
        np.square(error, out=error)
        error_sq += error.sum()
        field_sq += np.square(original, out=original).sum()
        max_error = max(max_error, np.sqrt(error.max()))
        changed_tags += np.count_nonzero(
            dominant_channels(chunk, orientation_min_eta) !=
            dominant_channels(restored, orientation_min_eta))

    retained = int(histogram @ np.arange(q + 1, dtype=np.int64))
    offset_bytes = 4 if retained <= np.iinfo(np.uint32).max else 8
    dense_bytes = field.nbytes
    # Count one global offset table for random cell access in either format.
    offset_table_bytes = (cells + 1) * offset_bytes
    csr_bytes = offset_table_bytes + csr_payload
    bitmask_bytes = offset_table_bytes + bitmask_payload
    p95_active = int(np.searchsorted(histogram.cumsum(), (95 * cells + 99) // 100))
    return {
        "mean_retained": retained / cells,
        "p95_retained": p95_active,
        "dense_bytes": dense_bytes,
        "csr_bytes": csr_bytes,
        "csr_to_dense": csr_bytes / dense_bytes,
        "bitmask_bytes": bitmask_bytes,
        "bitmask_to_dense": bitmask_bytes / dense_bytes,
        "max_abs_error": max_error,
        "rms_error": np.sqrt(error_sq / field.size),
        "relative_l2_error": np.sqrt(error_sq / field_sq) if field_sq else 0.0,
        "changed_dominant_voxels": changed_tags,
        "retained_histogram": ";".join(map(str, histogram)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="CSV report to create")
    parser.add_argument("snapshots", type=Path, nargs="+")
    parser.add_argument("--q", type=int, required=True)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0, 1e-5, 1e-4, 1e-3, 1e-2])
    parser.add_argument("--orientation-min-eta", type=float, default=0.55)
    parser.add_argument("--chunk-cells", type=int, default=65536)
    parser.add_argument("--timing-repeats", type=int, default=0,
                        help="CPU encode/decode repetitions after round-trip validation")
    args = parser.parse_args()
    if args.q <= 0 or args.chunk_cells <= 0:
        parser.error("q and chunk-cells must be positive")
    if args.timing_repeats < 0:
        parser.error("timing-repeats must be nonnegative")
    if any(not np.isfinite(t) or t < 0 for t in [*args.thresholds, args.orientation_min_eta]):
        parser.error("thresholds must be finite and nonnegative")

    columns = ["snapshot", "cells", "q", "threshold", "orientation_min_eta",
               "mean_retained", "p95_retained", "dense_bytes", "csr_bytes", "csr_to_dense",
               "bitmask_bytes", "bitmask_to_dense", "max_abs_error", "rms_error",
               "relative_l2_error", "changed_dominant_voxels",
               "retained_histogram"]
    if args.timing_repeats:
        columns += ["csr_encode_ms", "csr_decode_ms", "bitmask_encode_ms", "bitmask_decode_ms"]
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for path in args.snapshots:
            size = path.stat().st_size
            if not size or size % (4 * args.q):
                parser.error(f"{path} must contain complete float32 cells for q={args.q}")
            field = np.memmap(path, mode="r", dtype="<f4", shape=(size // (4 * args.q), args.q))
            for threshold in args.thresholds:
                row = evaluate(field, threshold, args.orientation_min_eta, args.chunk_cells)
                if args.timing_repeats:
                    row.update(benchmark(field, threshold, args.chunk_cells, args.timing_repeats))
                writer.writerow({"snapshot": path.name, "cells": len(field), "q": args.q,
                                 "threshold": threshold,
                                 "orientation_min_eta": args.orientation_min_eta, **row})
                stream.flush()


if __name__ == "__main__":
    main()

