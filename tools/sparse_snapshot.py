"""Pack and restore cell-major float32 phase-field snapshots."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
import struct

import numpy as np

from sparse_snapshot_codec import decode, encode, retained_mask


# Magic, layout code, cells, Q, retained values, applied threshold (little endian).
MAGIC = b"PFARCH1\0"
HEADER = struct.Struct("<8sBQQQd")
LAYOUTS = ("dense", "bitmask", "csr")
CHUNK_CELLS = 65536


@dataclass(frozen=True)
class Archive:
    layout: str
    cells: int
    q: int
    retained: int
    threshold: float

    @property
    def offset_dtype(self):
        return np.dtype("<u4" if self.retained <= np.iinfo(np.uint32).max else "<u8")

    @property
    def index_dtype(self):
        return np.dtype(np.min_scalar_type(self.q - 1)).newbyteorder("<")

    @property
    def mask_width(self):
        return (self.q + 7) // 8

    @property
    def indices_start(self):
        return HEADER.size + (self.cells + 1) * self.offset_dtype.itemsize

    @property
    def values_start(self):
        if self.layout == "bitmask":
            return self.indices_start + self.cells * self.mask_width
        return self.indices_start + self.retained * self.index_dtype.itemsize

    @property
    def size(self):
        if self.layout == "dense":
            return HEADER.size + self.cells * self.q * 4
        return self.values_start + self.retained * 4


def slices(cells, q):
    width = max(1, min(CHUNK_CELLS, (1 << 20) // q))
    for start in range(0, cells, width):
        yield slice(start, min(start + width, cells))


def write_at(stream, position, data):
    stream.seek(position)
    data.tofile(stream)


@contextmanager
def new_output(path):
    stream = path.open("xb")
    try:
        with stream:
            yield stream
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def pack(source, target, q, threshold):
    size = source.stat().st_size
    if not size or size % (4 * q):
        raise ValueError("input must contain complete little-endian float32 cells for Q")
    cells = size // (4 * q)
    field = np.memmap(source, mode="r", dtype="<f4", shape=(cells, q))
    retained = 0
    for region in slices(cells, q):
        chunk = field[region]
        if threshold and not np.isfinite(chunk).all():
            raise ValueError("thresholding requires finite amplitudes")
        retained += np.count_nonzero(retained_mask(chunk, threshold))

    dense = Archive("dense", cells, q, cells * q, 0.0)
    bitmask = Archive("bitmask", cells, q, retained, threshold)
    csr = replace(bitmask, layout="csr")
    # Dense wins size ties and keeps all original bits even if a threshold was requested.
    archive = min((dense, bitmask, csr), key=lambda choice: choice.size)
    with new_output(target) as out:
        out.write(HEADER.pack(MAGIC, LAYOUTS.index(archive.layout), cells, q,
                              archive.retained, archive.threshold))
        if archive.layout == "dense":
            for region in slices(cells, q):
                field[region].tofile(out)
        else:
            write_sparse(out, field, archive)
        if out.seek(0, 2) != archive.size:
            raise RuntimeError("archive size differs from its header")
    return archive


def write_sparse(out, field, archive):
    position = 0
    for region in slices(archive.cells, archive.q):
        offsets, indices, values = encode(field[region], archive.threshold, archive.layout)
        offsets = offsets.astype(archive.offset_dtype, copy=False) + position
        write_at(out, HEADER.size + region.start * archive.offset_dtype.itemsize, offsets[:-1])
        if archive.layout == "bitmask":
            index_offset = region.start * archive.mask_width
        else:
            index_offset = position * archive.index_dtype.itemsize
            indices = indices.astype(archive.index_dtype, copy=False)
        write_at(out, archive.indices_start + index_offset, indices)
        write_at(out, archive.values_start + position * 4, values)
        position += len(values)
    if position != archive.retained:
        raise ValueError("source changed while it was being packed")
    write_at(out, archive.indices_start - archive.offset_dtype.itemsize,
             np.array([position], dtype=archive.offset_dtype))


def read_header(source):
    with source.open("rb") as stream:
        header = stream.read(HEADER.size)
    if len(header) != HEADER.size:
        raise ValueError("incomplete snapshot header")
    magic, code, cells, q, retained, threshold = HEADER.unpack(header)
    if (magic != MAGIC or code >= len(LAYOUTS) or not cells or not q or
            retained > cells * q or not np.isfinite(threshold) or threshold < 0):
        raise ValueError("invalid snapshot header")
    archive = Archive(LAYOUTS[code], cells, q, retained, threshold)
    if archive.layout == "dense" and (archive.threshold or retained != cells * q):
        raise ValueError("invalid dense snapshot header")
    if source.stat().st_size != archive.size:
        raise ValueError("snapshot size differs from its header")
    return archive


def mapped(source, dtype, offset, shape):
    if 0 in shape:
        return np.empty(shape, dtype=dtype)
    return np.memmap(source, mode="r", dtype=dtype, offset=offset, shape=shape)


def read_sparse(source, out, archive):
    offsets = mapped(source, archive.offset_dtype, HEADER.size, (archive.cells + 1,))
    values = mapped(source, "<f4", archive.values_start, (archive.retained,))
    if offsets[0] != 0 or offsets[-1] != len(values):
        raise ValueError("invalid snapshot offset table")
    if archive.layout == "bitmask":
        indices = mapped(source, "u1", archive.indices_start,
                         (archive.cells, archive.mask_width))
    else:
        indices = mapped(source, archive.index_dtype, archive.indices_start, (archive.retained,))

    for region in slices(archive.cells, archive.q):
        offsets_chunk = offsets[region.start:region.stop + 1]
        first, end = int(offsets_chunk[0]), int(offsets_chunk[-1])
        if end > len(values) or np.any(offsets_chunk[1:] < offsets_chunk[:-1]):
            raise ValueError("invalid snapshot offset table")
        counts = np.diff(offsets_chunk)
        if archive.layout == "bitmask":
            keys = indices[region]
            mask = np.unpackbits(keys, axis=1, count=archive.q, bitorder="little")
            if np.any(np.count_nonzero(mask, axis=1) != counts):
                raise ValueError("bitmask does not match the snapshot offset table")
            restored = np.zeros((region.stop - region.start, archive.q), dtype="<f4")
            restored[mask.view(bool)] = values[first:end]
        else:
            keys = indices[first:end]
            if np.any(keys >= archive.q) or np.any(counts > archive.q):
                raise ValueError("invalid sparse channel indices")
            # Each cell's channels are strictly ascending in a valid archive.
            nonempty_starts = (offsets_chunk[:-1][counts != 0] - first).astype(np.intp)
            bad_order = keys[1:] <= keys[:-1]
            bad_order[nonempty_starts[1:] - 1] = False
            if np.any(bad_order):
                raise ValueError("sparse channel indices are not strictly ascending")
            restored = decode((offsets_chunk - first, keys, values[first:end]), archive.q, "csr")
        restored.tofile(out)


def unpack(source, target):
    archive = read_header(source)
    with new_output(target) as out:
        if archive.layout == "dense":
            field = mapped(source, "<f4", HEADER.size, (archive.cells, archive.q))
            for region in slices(archive.cells, archive.q):
                field[region].tofile(out)
        else:
            read_sparse(source, out, archive)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack_parser = commands.add_parser("pack", help="choose the smallest archive format")
    unpack_parser = commands.add_parser("unpack", help="restore the raw float32 field")
    for command in pack_parser, unpack_parser:
        command.add_argument("source", type=Path)
        command.add_argument("target", type=Path)
    pack_parser.add_argument("--q", required=True, type=int)
    pack_parser.add_argument("--threshold", default=0.0, type=float,
                             help="opt in to discarding amplitudes at or below this magnitude")
    args = parser.parse_args()
    try:
        if args.command == "pack":
            if args.q <= 0 or not np.isfinite(args.threshold) or args.threshold < 0:
                raise ValueError("Q must be positive and the threshold finite and nonnegative")
            archive = pack(args.source, args.target, args.q, args.threshold)
        else:
            archive = unpack(args.source, args.target)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"error: {error}\n")
    print(f"layout={archive.layout} cells={archive.cells} q={archive.q} "
          f"threshold={archive.threshold:g} archive_bytes={archive.size}")


if __name__ == "__main__":
    main()

