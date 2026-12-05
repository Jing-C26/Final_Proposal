"""NumPy codecs for cell-major float32 phase-field data."""

import numpy as np


def retained_mask(field, threshold):
    # Preserve negative zero, as well as every nonzero value, in the lossless trial.
    return field.view("<u4") != 0 if threshold == 0 else np.abs(field) > threshold


def encode(field, threshold, layout):
    keep = retained_mask(field, threshold)
    offset_dtype = "<u4" if field.size <= np.iinfo(np.uint32).max else "<u8"
    offsets = np.empty(len(field) + 1, dtype=offset_dtype)
    offsets[0] = 0
    np.cumsum(np.count_nonzero(keep, axis=1), dtype=offset_dtype, out=offsets[1:])
    if layout == "bitmask":
        indices = np.packbits(keep, axis=1, bitorder="little")
    else:
        channel_dtype = np.min_scalar_type(field.shape[1] - 1)
        indices = np.nonzero(keep)[1].astype(channel_dtype, copy=False)
    return offsets, indices, field[keep]


def decode(encoded, q, layout):
    offsets, indices, values = encoded
    restored = np.zeros((len(offsets) - 1, q), dtype=values.dtype)
    if layout == "bitmask":
        keep = np.unpackbits(indices, axis=1, count=q, bitorder="little")
        restored[keep.view(bool)] = values
    else:
        rows = np.repeat(np.arange(len(restored)), np.diff(offsets).astype(np.intp))
        restored[rows, indices] = values
    return restored
