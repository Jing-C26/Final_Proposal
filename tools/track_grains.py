"""Identify and track 3-D grains in phasefield solver snapshots."""

import argparse
import csv
import json
import math
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage


def load_run(run_dir):
    settings = dict(line.split("=", 1) for line in
                    (run_dir / "run_summary.txt").read_text().splitlines() if "=" in line)
    if settings.get("snapshot_interval") == "0" or settings.get("snapshot_fields") == "false":
        raise ValueError("the CPU reference requires full field snapshots; enable snapshot_fields")
    shape = tuple(reversed(tuple(map(int, settings["grid"].split("x")))))
    q, steps = int(settings["q"]), int(settings["steps"])
    dx, dt = float(settings["dx"]), float(settings["dt"])
    if (len(shape) != 3 or min(*shape, q) <= 0 or steps < 0 or
            not all(math.isfinite(v) and v > 0 for v in (dx, dt))):
        raise ValueError("invalid grid or parameters in run_summary.txt")

    with (run_dir / "snapshots.csv").open(newline="") as f:
        frames = [(int(row["step"]), float(row["time"])) for row in csv.DictReader(f)]
    if (not frames or frames[0][0] != 0 or frames[-1][0] > steps or
            any(not math.isfinite(t) for _, t in frames) or
            any(a[0] >= b[0] or a[1] >= b[1] for a, b in zip(frames, frames[1:]))):
        raise ValueError("snapshots.csv must contain strictly ordered snapshots starting at step 0")
    suffix = ".f32" if settings.get("field_output", "fp32") == "fp32" else ".pf16"
    inputs = [(step, time, run_dir / f"snapshot_{step:08d}{suffix}") for step, time in frames]
    if frames[-1][0] < steps:
        inputs.append((steps, steps * dt, run_dir / f"final_eta{suffix}"))
    for _, _, path in inputs:
        field_layout(path, shape, q)
    return shape, q, dx, inputs


_FIELD_HEADER = struct.Struct("<8s5I")


def field_layout(path, shape, q):
    with path.open("rb") as source:
        header = source.read(_FIELD_HEADER.size)
    dtype, offset = "<f4", 0
    if header.startswith(b"PFIELD1\0"):
        if len(header) != _FIELD_HEADER.size:
            raise ValueError(f"truncated field header in {path}")
        _, encoding, nx, ny, nz, channels = _FIELD_HEADER.unpack(header)
        if (nz, ny, nx, channels) != (*shape, q) or encoding not in (1, 2):
            raise ValueError(f"invalid field shape or encoding in {path}")
        dtype = "<f2" if encoding == 1 else "<u2"
        offset = _FIELD_HEADER.size
    elif path.suffix == ".pf16":
        raise ValueError(f"invalid field header in {path}")
    if path.stat().st_size != offset + math.prod(shape) * q * np.dtype(dtype).itemsize:
        raise ValueError(f"incorrect field size in {path}")
    return dtype, offset


def dominant_orientation(path, shape, q, min_eta):
    dtype, offset = field_layout(path, shape, q)
    field = np.memmap(path, dtype=dtype, mode="r", shape=(*shape, q), offset=offset)
    orientation = np.empty(shape, dtype=np.int32)
    for z, slab in enumerate(field):
        if slab.dtype.kind == "u":
            slab = slab.astype(np.float32) * (1.0 / 32768)
        elif slab.dtype.itemsize == 2:
            slab = slab.astype(np.float32)
        if not np.isfinite(slab).all():
            raise ValueError(f"non-finite phase field in {path}, z={z}")
        winner = slab.argmax(axis=-1)
        amplitude = np.take_along_axis(slab, winner[..., None], axis=-1)[..., 0]
        orientation[z] = np.where(amplitude >= min_eta, winner, -1)
    return orientation


def periodic_components(mask):
    labels, count = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, 1))
    parent = np.arange(count + 1)

    def root(label):
        while parent[label] != label:
            parent[label] = parent[parent[label]]
            label = parent[label]
        return label

    for axis in range(3):
        faces = np.moveaxis(labels, axis, 0)
        left, right = faces[0], faces[-1]
        joins = (left != 0) & (right != 0) & (left != right)
        for a, b in np.unique(np.column_stack((left[joins], right[joins])), axis=0):
            a, b = root(a), root(b)
            parent[max(a, b)] = min(a, b)
    # Parents are always smaller labels, so one ascending pass resolves each root.
    for label in range(1, count + 1):
        parent[label] = parent[parent[label]]
    return parent[labels]


def segment(orientation, min_voxels):
    labels = np.zeros(orientation.shape, dtype=np.int32)
    channels = [-1]
    for channel in np.unique(orientation):
        if channel < 0:
            continue
        local = periodic_components(orientation == channel)
        sizes = np.bincount(local.ravel())
        valid = np.flatnonzero(sizes[1:] >= min_voxels) + 1
        mapping = np.zeros(sizes.size, dtype=np.int32)
        mapping[valid] = np.arange(len(channels), len(channels) + valid.size)
        selected = local > 0
        labels[selected] = mapping[local[selected]]
        channels.extend([int(channel)] * valid.size)
    return labels, np.asarray(channels, dtype=np.int32)


def overlap_graph(previous, previous_channel, labels, channels, min_overlap):
    parents, children = defaultdict(list), defaultdict(list)
    if previous is None:
        return parents, children
    same_channel = (previous > 0) & (labels > 0)
    same_channel &= previous_channel[previous] == channels[labels]
    stride = len(channels)
    pair_ids = previous[same_channel].astype(np.int64) * stride + labels[same_channel]
    pairs, counts = np.unique(pair_ids, return_counts=True)
    for pair, count in zip(pairs, counts):
        if count >= min_overlap:
            old, new = divmod(int(pair), stride)
            parents[new].append((old, int(count)))
            children[old].append((new, int(count)))
    for links in (parents, children):
        for matches in links.values():
            matches.sort(key=lambda item: (-item[1], item[0]))
    return parents, children


def periodic_centroids(labels, sizes):
    ids = labels.ravel()
    positions = np.indices(labels.shape, sparse=True)
    centres = []
    for axis, length in enumerate(labels.shape):
        angle = positions[axis] * (2 * np.pi / length)
        moments = [np.bincount(ids, weights=np.broadcast_to(fn(angle), labels.shape).ravel(),
                               minlength=len(sizes)) for fn in (np.cos, np.sin)]
        center = np.mod(np.arctan2(moments[1], moments[0]) * length / (2 * np.pi), length)
        center[np.isclose(center, length, rtol=0, atol=1e-9)] = 0
        # A circular mean is undefined when the first circular moment cancels.
        center[np.hypot(*moments) <= sizes * 1e-10] = np.nan
        centres.append(center)
    return centres[::-1]


def track(args, output):
    shape, q, dx, inputs = load_run(args.run_dir)
    output.mkdir()
    previous = previous_channels = None
    previous_ids = np.zeros(1, dtype=np.int64)
    previous_sizes = np.zeros(1, dtype=np.int64)
    previous_step = ""
    next_id = 1
    with (output / "grains.csv").open("w", newline="") as grains_file, \
            (output / "events.csv").open("w", newline="") as events_file, \
            (output / "overlaps.csv").open("w", newline="") as overlaps_file:
        grains, events, overlaps = map(csv.writer, (grains_file, events_file, overlaps_file))
        grains.writerow(("step", "time", "grain_id", "orientation", "voxels", "volume",
                         "equivalent_radius", "center_x", "center_y", "center_z",
                         "voxel_change", "gained_voxels", "lost_voxels"))
        events.writerow(("step", "previous_step", "event", "predecessor_ids", "successor_ids"))
        overlaps.writerow(("step", "previous_step", "parent_id", "child_id", "shared_voxels"))
        for step, time, path in inputs:
            labels, channels = segment(
                dominant_orientation(path, shape, q, args.min_eta), args.min_voxels)
            sizes = np.bincount(labels.ravel(), minlength=len(channels))
            centres = periodic_centroids(labels, sizes)
            parents, children = overlap_graph(previous, previous_channels, labels, channels,
                                              args.min_overlap)
            ids = np.zeros(len(channels), dtype=np.int64)
            for new in range(1, len(ids)):
                candidates = parents.get(new, ())
                chosen = candidates[0][0] if candidates else None
                if chosen is not None and children[chosen][0][0] == new:
                    ids[new] = previous_ids[chosen]
                else:
                    ids[new] = next_id
                    next_id += 1
                for old, count in candidates:
                    overlaps.writerow((step, previous_step, previous_ids[old], ids[new], count))
                if not candidates:
                    event = "initial" if previous is None else "appearance"
                    events.writerow((step, previous_step, event, "", ids[new]))
                elif len(candidates) > 1:
                    events.writerow((step, previous_step, "merge",
                                     ";".join(str(previous_ids[old]) for old, _ in candidates),
                                     ids[new]))
                count = int(sizes[new])
                volume = count * dx**3
                center = [f"{c[new] * dx:.9g}" if np.isfinite(c[new]) else "" for c in centres]
                change = gained = lost = ""
                if chosen is not None and ids[new] == previous_ids[chosen]:
                    old_count = int(previous_sizes[chosen])
                    shared = candidates[0][1]
                    change, gained, lost = count - old_count, count - shared, old_count - shared
                grains.writerow((step, time, ids[new], channels[new], count, volume,
                                 (3 * volume / (4 * math.pi))**(1/3), *center,
                                 change, gained, lost))
            for old in range(1, len(previous_ids)):
                matches = children.get(old, ())
                if not matches:
                    events.writerow((step, previous_step, "disappearance", previous_ids[old], ""))
                elif len(matches) > 1:
                    events.writerow((step, previous_step, "split", previous_ids[old],
                                     ";".join(str(ids[new]) for new, _ in matches)))
            np.save(output / f"grain_ids_{step:08d}.npy", ids[labels], allow_pickle=False)
            print(f"Step {step}: {len(channels) - 1} grains")
            previous, previous_channels = labels, channels
            previous_sizes, previous_ids, previous_step = sizes, ids, step
    metadata = {"shape_zyx": shape, "q": q, "dx": dx, "steps": [step for step, _, _ in inputs],
                "min_eta": args.min_eta, "min_voxels": args.min_voxels,
                "min_overlap": args.min_overlap, "connectivity": "periodic 6-neighbor"}
    (output / "tracking.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="solver output directory")
    parser.add_argument("--output", type=Path, help="new directory, defaults to RUN_DIR/grain_tracking")
    parser.add_argument("--min-eta", type=float, default=0.5, help="minimum dominant eta (default 0.5)")
    parser.add_argument("--min-voxels", type=int, default=8, help="minimum grain size (default 8)")
    parser.add_argument("--min-overlap", type=int, default=1, help="minimum shared voxels (default 1)")
    args = parser.parse_args()
    if not math.isfinite(args.min_eta) or args.min_eta < 0 or min(args.min_voxels, args.min_overlap) <= 0:
        parser.error("min-eta must be finite and nonnegative; min-voxels and min-overlap must be positive")
    try:
        track(args, args.output or args.run_dir / "grain_tracking")
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"Grain tracking failed: {exc}\n")


if __name__ == "__main__":
    main()
