# Added in this fork (2027-01-01). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE). Adapted from the RelayVSR fork's
# refvsr_inference/models/wan/_tile_kernels.py (Apache License 2.0).
"""INT8 attention within windows, as two CUDA C kernels (attention.cu), for the DiT
(dit_attention.py) and FlashDecoder (models/flashdecoder/_int8.py). Not bit-identical.

``prepare`` turns the output of the linear layers into INT8: normalized, and rotated by the
place in the video. Only distances matter to the attention, so a KV plane (the INT8 keys and
values of a frame) never changes, and is all that a cache holds. A part common to all keys
adds the same to every score of a query, which softmax ignores: the mean of the video's
first keys is taken away, so that INT8 holds what differs.

``attend`` works on tiles, a few strips of 4x4 queries that read the same strips of keys.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from .int8_linear import Chunked
from .nvrtc import LATER, Kernels, Pointers, stream

THETA = 10000.0  # of the rotary embedding
STRIP = 4  # tokens, both ways
UNIT = 4  # strips of keys that arrive together


def tile_row(queries, size, pairs, corner, grid, sees):
    """A tile of TILES (attention.cu) in a frame of ``grid`` strips: strips of ``queries``
    (row, column), up to ``size`` of them; ``pairs`` of neighbouring strips of keys (row,
    column of the first), the likely most important ones first, from the row and column
    ``corner`` on; ``sees(query, pair)``: whether all of a strip's queries see all of it."""
    rows, columns = grid
    # Small weights are more precise when they come before the large ones, but every query
    # needs something to see from the start.
    start = [pair for pair in reversed(pairs) if all(sees(query, pair) for query in queries)]
    start = start[: UNIT // 2]
    if len(start) == UNIT // 2:
        pairs = start + [pair for pair in reversed(pairs) if pair not in start]
    strips = []
    for pair in pairs:
        first = pair[0] * columns + pair[1]
        cut = sum(1 << i for i, query in enumerate(queries) if not sees(query, pair))
        strips += [
            first | (pair[0] - corner[0]) << 16 | (pair[1] - corner[1]) // 2 << 24,
            min(first + 1, rows * columns - 1) | cut << 16,
        ]
    while len(strips) % UNIT:
        strips += [255 << 16, 15 << 16]  # far outside: nobody sees it
    return [
        *(row * columns + column for row, column in queries), *[-1] * (size - len(queries)),
        corner[0] << 16 | corner[1], len(strips), *strips,
    ]  # fmt: skip


class Weights(NamedTuple):
    """What ``prepare`` applies besides the rotary embedding, all FP32: weights of the
    queries [heads, dim] and keys [kv_heads, dim], and parts [kv_heads, dim] that come off
    the turned keys and off the values (None: nothing)."""

    query: torch.Tensor
    key: torch.Tensor
    key_mean: torch.Tensor
    value_mean: torch.Tensor | None = None


class WindowAttention:
    """For one grid of tokens [height, width]. Before the first block of a chunk:
    start(its first frame, how many). ``heads`` of queries, which share ``kv_heads`` of keys
    and values, of ``dim`` channels; ``eps`` of the norms of queries, keys and values;
    ``pairs`` of channels turn with the frame, and with the row (the rest: with the column).
    ``tables`` of tile_row()s for tiles of ``tile`` strips that read up to ``strips``
    strips in up to ``planes`` KV planes; ``together``: how many heads and frames a tile
    works on at once."""

    FILES = "common.cu", "attention.cu"

    def __init__(
        self, height, width, device, *, heads, kv_heads, dim, joint, eps, pairs, tables, tile,
        strips, planes, together, window, whole, files=(), **macros,
    ):  # fmt: skip
        self.height, self.width, self.device = height, width, torch.device(device)
        self.heads, self.kv_heads, self.dim, self.eps = heads, kv_heads, dim, eps
        self.bytes = self.plane_bytes(height, width, kv_heads, dim)
        self.count = -(-height // STRIP) * -(-width // STRIP)
        self.planes, self.together, self.angles, self.frames = planes, together, None, 0
        make = {"device": self.device}
        length = tile + 2 + strips
        self.tables = []
        for table in tables:
            table = torch.tensor([row + [0] * (length - len(row)) for row in table])
            self.tables.append((table - (table >= 1 << 31) * (1 << 32)).int().to(self.device))
        self.counter = torch.zeros(1, dtype=torch.int32, **make)
        self.processors = torch.cuda.get_device_properties(self.device).multi_processor_count
        softmax_scale = math.log2(math.e) / math.sqrt(dim)  # for exponents of 2
        with torch.cuda.device(self.device):
            self.kernels = Kernels(
                self.FILES + files, D=dim, HEADS=heads, KV_HEADS=kv_heads, JOINT=int(joint),
                TILE=tile, HEADS_TOGETHER=together[0], FRAMES_TOGETHER=together[1], UNIT=UNIT,
                STRIPS=strips, MOST_PLANES=planes, WINDOW_ROWS=window[0],
                WINDOW_COLUMNS=window[1], WHOLE=int(whole),
                SOFTMAX_SCALE=f"{softmax_scale}f", **macros,
            )  # fmt: skip
        self.warps = tile * together[0] * together[1]
        # Three units, the tile's part of the table, the planes and seven counters.
        self.shared = 3 * UNIT * (2 * STRIP**2 * dim + 16) + 4 * (length + 1 + 2 * planes + 7)
        self.launches = {}
        counts = (pairs[0], pairs[1], dim // 2 - pairs[0] - pairs[1])
        self.frequencies = [
            THETA ** (-torch.arange(count, dtype=torch.float64, **make) / count) for count in counts
        ]
        rows, columns = (
            self._turns(torch.arange(size, dtype=torch.float64, **make), part)
            for size, part in zip((height, width), self.frequencies[1:])
        )
        self.space = rows[:, None].expand(-1, width, -1, -1), columns[None].expand(height, -1, -1, -1)

    @staticmethod
    def plane_bytes(height, width, kv_heads, dim):
        """Of a KV plane: INT8 keys and values, and four floats for each strip and head."""
        count = -(-height // STRIP) * -(-width // STRIP)
        return -(-kv_heads * count * (2 * STRIP**2 * dim + 16) // 256) * 256

    @staticmethod
    def _turns(positions, frequencies):
        angles = positions[:, None] * frequencies
        return torch.stack((angles.cos(), angles.sin()), -1).half()

    def start(self, first, frames):
        """The rotary embedding of the new frames, whose blocks come next."""
        positions = torch.arange(first, first + frames, dtype=torch.float64, device=self.device)
        time = self._turns(positions, self.frequencies[0])[:, None, None]
        grid = frames, self.height, self.width, -1, -1
        self.angles = torch.cat((time.expand(grid), *(part.expand(grid) for part in self.space)), -2)
        self.angles = self.angles.contiguous()
        self.frames = frames

    def turned(self, keys):
        """``keys`` [tokens, dim] of a head in FP32, turned by the rotary embedding."""
        cosine, sine = self.angles.view(-1, self.dim // 2, 2).float().unbind(-1)
        even, odd = keys[:, 0::2], keys[:, 1::2]
        x, y = even * cosine - odd * sine, even * sine + odd * cosine
        return torch.stack((x, y), -1).flatten(1)

    def _launch(self, name, blocks, threads, arguments, shared=0, variant=0):
        """The kernel ``name``, bound once for each number of new frames and variant."""
        key = name, self.frames, variant
        if key not in self.launches:
            with torch.cuda.device(self.device):
                self.launches[key] = self.kernels.bind(name, blocks, threads, arguments, shared)
        return self.launches[key]

    def prepare(self, projected, weights, squares=None):
        """(queries, their scales, a KV plane for each new frame) from the linear layers'
        [1, tokens, Q K V] in BF16 and, for joint norms, the sums of the squares of each head
        [tokens, 3 * heads]."""
        frames, make = self.frames, {"device": self.device}
        shape = frames, self.heads, self.count, STRIP**2
        queries = torch.empty(*shape, self.dim, dtype=torch.int8, **make)
        scales = torch.empty(shape, **make)
        planes = [torch.empty(self.bytes, dtype=torch.int8, **make) for _ in range(frames)]
        launch = self._launch(
            "prepare", (self.processors,), 16 * 32,
            (LATER, LATER, LATER, LATER, LATER, LATER, *self.eps, LATER, LATER, LATER,
             Pointers(self.planes), frames, self.height, self.width),
        )  # fmt: skip
        launch(stream(), projected, squares, *weights, self.angles, queries, scales, planes)
        return queries, scales, planes

    def attend(self, queries, scales, planes, table=0):
        """The attention's output, as a Chunked. ``planes``: all KV planes, those of the new
        frames first; ``table``: which of the tables."""
        output, output_scales = self._output(self.dim)
        tiles = self.tables[table]
        launch = self._launch(
            "attend", (2 * self.processors,), self.warps * 32,
            (LATER, LATER, Pointers(self.planes), LATER, LATER, tiles, self.counter, len(tiles),
             self.frames // self.together[1], self.height, self.width),
            self.shared, table,
        )  # fmt: skip
        launch(stream(), queries, scales, planes, output, output_scales)
        return self._chunked(output, output_scales)

    def _output(self, dim):
        tokens = self.frames * self.height * self.width
        return (
            torch.empty(tokens, self.heads * dim, dtype=torch.int8, device=self.device),
            torch.empty(tokens, self.heads, device=self.device),
        )

    def _chunked(self, values, scales):
        shape, columns = torch.Size((1, *values.shape)), values.shape[1]
        dim = columns // self.heads
        return Chunked(values, scales, shape, torch.bfloat16, dim, columns, dim, self.heads, 1)
