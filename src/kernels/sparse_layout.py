"""CPU-only tile directory for sparse bias on otherwise dense Scene attention."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int32]


@dataclass(frozen=True)
class SparseLayout:
    offsets: IntArray
    tile_offsets: IntArray
    tile_directory: IntArray
    pair_slots: IntArray
    edge_to_pair: IntArray
    unique_pair_positions: IntArray

    @property
    def pair_capacity(self) -> int:
        """Include one unused sentinel, including for completely empty graphs."""
        return self.unique_pair_positions.size + 1

    @property
    def metadata_bytes(self) -> int:
        return sum(a.nbytes for a in (self.offsets, self.tile_offsets, self.tile_directory,
                                     self.pair_slots, self.edge_to_pair))


def build_sparse_layout(offsets: Sequence[int], edge_positions: Sequence[int],
                        edge_valid: Sequence[bool] | None = None) -> SparseLayout:
    """Map production compact dense-pair indices to unique directed pairs.

    Invalid edge capacity may carry arbitrary positions. Valid edges must point
    inside a segment. Duplicate edges preserve their input routing order; callers
    accumulate their FP32 weights before casting the unique bias to QKV dtype.
    tile_offsets[:B+1] index the row-major directory, and its last element stores
    the live unique-pair count for clearing unused bias-gradient capacity.
    """
    off = np.asarray(offsets, dtype=np.int64)
    edges = np.asarray(edge_positions, dtype=np.int64)
    valid = (np.ones(edges.shape, dtype=np.bool_) if edge_valid is None
             else np.asarray(edge_valid, dtype=np.bool_))
    limit = np.iinfo(np.int32).max
    if (off.ndim != 1 or off.size == 0 or off[0] != 0 or np.any(np.diff(off) < 0)
            or off[-1] > limit):
        raise ValueError('offsets must be nondecreasing int32 positions starting at zero')
    if edges.ndim != 1 or valid.shape != edges.shape:
        raise ValueError('edge positions and validity must be matching vectors')
    lengths = np.diff(off)
    dense_offsets = np.concatenate(([0], np.cumsum(lengths * lengths)))
    if dense_offsets[-1] > limit:
        raise ValueError('compact dense-pair indices must fit int32')
    if np.any(edges[valid] < 0) or np.any(edges[valid] >= dense_offsets[-1]):
        raise ValueError('valid edge position is outside the compact pair table')
    unique, inverse = np.unique(edges[valid], return_inverse=True)
    route = np.full(edges.shape, unique.size, dtype=np.int32)
    route[valid] = inverse.astype(np.int32)
    side = (lengths + 31) // 32
    directory_offsets = np.concatenate(([0], np.cumsum(side * side)))
    if directory_offsets[-1] > limit or unique.size > limit:
        raise ValueError('sparse directory and pair indices must fit int32')
    directory = np.full(int(directory_offsets[-1]), -1, dtype=np.int32)
    seg = np.searchsorted(dense_offsets, unique, side='right') - 1
    row, col = np.divmod(unique - dense_offsets[seg], lengths[seg])
    tile_ids = directory_offsets[seg] + (row // 32) * side[seg] + col // 32
    active, first, inverse_tiles = np.unique(tile_ids, return_index=True, return_inverse=True)
    # Keep the original first-pair tile order. This makes the vectorized builder
    # byte-identical to the initial checked loop, including repeated offsets.
    order = np.argsort(first)
    sorted_to_stable = np.empty(active.size, dtype=np.int32)
    sorted_to_stable[order] = np.arange(active.size, dtype=np.int32)
    directory[active[order]] = np.arange(active.size, dtype=np.int32)
    pair_slots = np.full((active.size, 32, 32), -1, dtype=np.int32)
    pair_slots[sorted_to_stable[inverse_tiles], row % 32, col % 32] = np.arange(
        unique.size, dtype=np.int32)
    return SparseLayout(off.astype(np.int32),
                        np.append(directory_offsets, unique.size).astype(np.int32),
                        directory, pair_slots, route, unique.astype(np.int32))
