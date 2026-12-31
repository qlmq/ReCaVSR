# Added in this fork (2026-12-24). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE). 2027-01-01: the attention in CUDA C.
"""INT8 inference of FlashDecoder's transformer blocks (``--decoder-precision int8``).

INT8 linear layers with the RMSNorms, SwiGLU and residuals fused into them, and INT8 local
attention (kernels/window_attention.py). The trained attention centres a window of 24x24
tokens on every query. The backbone, whose output is far more sensitive to the window, keeps
to it: a tile of 4x8 queries reads the union of their windows, and masks it. The temporal
refinement, which has four frames of queries and eight of keys, skips that: all the queries
of a tile attend to the 24x24 tokens around the tile, and every second block moves its tiles
by half their size, so that their edges do not add up.

Three changes that leave the attention as it is keep its INT8 error low. The video's first
frames tell them (Setup):
- A part common to all keys adds the same to every score of a query, which softmax ignores.
  The keys' mean is taken away.
- So is the values' mean, which is most of a value: the output lacks it then, and the bias of
  the layer that follows makes up for it.
- The keys are divided, the queries multiplied, by the square root of the ratio of their
  magnitudes, channel by channel (the same for both channels of a pair that RoPE turns).
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from ...kernels.int8_linear import Int8Linear, Int8SwiGLU, quantize
from ...kernels.window_attention import STRIP, UNIT, Weights, WindowAttention, tile_row

HEADS, GROUPS, HEAD = 8, 2, 64  # of queries, of keys and values, channels of each
WINDOW = 24  # tokens, both ways
PAIRS = 8, 12  # of channels that turn with the frame, and with the row


def _by_distance(tile, rows, columns):
    """Pairs of neighbouring strips in ``rows`` and ``columns``, those next to ``tile`` first."""
    y = sum(strip[0] for strip in tile) / len(tile)
    x = sum(strip[1] for strip in tile) / len(tile)
    pairs = [(row, column) for row in rows for column in columns[::2]]
    return sorted(pairs, key=lambda at: abs(at[0] - y) + abs(at[1] + 0.5 - x))


def backbone_tiles(height, width):
    """TILES (attention.cu) of two strips of queries, with all keys in their windows."""
    grid = rows, columns = -(-height // STRIP), -(-width // STRIP)
    reach = WINDOW // 2

    def sees(query, pair):
        return all(
            max(STRIP * (at + 1) - 1 - reach, 0) <= STRIP * first
            and STRIP * (first + count) <= min(STRIP * at + reach, size)
            for at, first, count, size in zip(query, pair, (1, 2), (height, width))
        )

    table = []
    for y in range(rows):
        for x in range(0, columns, 2):
            tile = [(y, column) for column in (x, x + 1) if column < columns]
            near = range(max(y - 3, 0), min(y + 4, rows)), range(max(x - 3, 0), min(x + 5, columns))
            corner = near[0][0], near[1][0]
            table.append(tile_row(tile, 2, _by_distance(tile, *near), corner, grid, sees))
    return table


def refinement_tiles(height, width, shift):
    """TILES of 2x2 strips of queries, with the keys in the 6x6 strips around each; the tiles
    start ``shift`` strips before the frame."""
    grid = rows, columns = -(-height // STRIP), -(-width // STRIP)

    def sees(query, pair):  # all but the part outside the frame
        return STRIP * (pair[0] + 1) <= height and STRIP * (pair[1] + 2) <= width

    table = []
    for y in range(-shift, rows, 2):
        for x in range(-shift, columns, 2):
            tile = [
                (row, column) for row in (y, y + 1) for column in (x, x + 1)
                if 0 <= row < rows and 0 <= column < columns
            ]  # fmt: skip
            near = range(max(y - 2, 0), min(y + 4, rows)), range(max(x - 2, 0), min(x + 4, columns))
            corner = near[0][0], near[1][0]
            table.append(tile_row(tile, 4, _by_distance(tile, *near), corner, grid, sees))
    return table


class FrameAttention(WindowAttention):
    """The attention of ``frames`` new frames and as many before them, in the backbone (1) or
    the temporal refinement (4), for one grid of tokens [height, width]."""

    def __init__(self, height, width, frames, eps, device):
        if frames == 1:
            tables, tile, strips = [backbone_tiles(height, width)], 2, 7 * 8
        else:
            tables = [refinement_tiles(height, width, shift) for shift in (0, 1)]
            tile, strips = 4, 6 * 6
        window = (WINDOW, WINDOW) if frames == 1 else (1 << 16, 1 << 16)  # anything in the frame
        super().__init__(
            height, width, device, heads=HEADS, kv_heads=GROUPS, dim=HEAD, joint=False,
            eps=(0.0, *eps), pairs=PAIRS, tables=tables, tile=tile, strips=strips,
            planes=2 * frames, together=(8 // tile, 1), window=window, whole=False,
        )  # fmt: skip


class Setup(NamedTuple):
    """What a video's first frames set for the attention of a block."""

    weights: Weights
    bias: torch.Tensor  # of the layer after the attention


class Int8Cache(NamedTuple):
    """The KV planes of a group of frames (window_attention.py), and the video's Setup."""

    planes: list[torch.Tensor]
    setup: Setup


class Int8Block(nn.Module):
    """A _StreamingTransformerBlock on CUDA with INT8 weights and activations. ``shifted``:
    whether its tiles are, in the temporal refinement."""

    def __init__(self, block, *, frames, shifted):
        super().__init__()
        attention, feed_forward = block.attention, block.feed_forward
        shape = attention.num_heads, attention.num_kv_groups, attention.head_dim
        if shape != (HEADS, GROUPS, HEAD):
            raise ValueError(f"Unsupported attention for INT8: {shape}.")
        self.frames, self.table = frames, int(shifted and frames > 1)
        self.attention_norm, self.feed_forward_norm = block.attention_norm, block.feed_forward_norm
        self.key_norm, self.value_norm = attention.key_norm, attention.value_norm
        self.qkv = Int8Linear(attention.query, attention.key, attention.value)
        # The weight of the values' norm goes into the layer after the attention.
        output = attention.output
        output.weight = nn.Parameter(
            output.weight * attention.value_norm.weight.repeat(HEADS), requires_grad=False
        )
        self.output = Int8Linear(output)
        # From the values' mean [GROUPS * HEAD] to that layer's output.
        by_head = output.weight.float().view(-1, GROUPS, HEADS // GROUPS, HEAD)
        self.register_buffer("mean_weight", by_head.sum(2).flatten(1))
        self.gate_up = Int8SwiGLU(feed_forward.gate, feed_forward.up)
        self.down = Int8Linear(feed_forward.down)

    def setup(self, projected, attention):
        """The Setup from the first ``projected`` queries, keys and values."""
        parts = projected[0].split(HEAD, -1)  # by head, for the memory
        own = HEADS // GROUPS
        weight = self.key_norm.weight.float()

        def normalized(part, norm):
            part = part.float()
            return part * (part.square().mean(-1, keepdim=True) + norm.eps).rsqrt()

        def of_pairs(squares):
            squares = squares.view(-1, 2).mean(-1).repeat_interleave(2)
            return squares + 0.01 * squares.mean()  # no channel far below the others

        balances, means = [], []
        for group in range(GROUPS):
            queries = parts[group * own : (group + 1) * own]
            query = sum(part.float().square().mean(0) for part in queries) / own
            keys = normalized(parts[HEADS + group], self.key_norm) * weight
            turned = attention.turned(keys)
            mean = turned.mean(0)
            key = (turned.square().mean(0) - mean.square()).clamp(min=0)
            # The channels that turn with the frame will not keep their mean.
            time = 2 * PAIRS[0]
            key[:time] = keys.square().mean(0)[:time]
            balances.append((of_pairs(key) / of_pairs(query).clamp(min=1e-12)) ** 0.25)
            means.append(mean)
        balance, mean = torch.stack(balances), torch.stack(means)
        values = torch.stack(
            [normalized(part, self.value_norm).mean(0) for part in parts[HEADS + GROUPS :]]
        )
        weights = Weights(
            balance.repeat_interleave(own, 0), weight / balance, mean / balance, values
        )
        return Setup(weights, self.output.bias + self.mean_weight @ values.flatten())

    def forward(self, hidden, cache, attention):
        """hidden: contiguous BF16 [1, T, C]; ``attention``: a FrameAttention, started."""
        with torch.cuda.device(hidden.device):
            norm = self.attention_norm
            projected = self.qkv(quantize(hidden, rms_norm=(norm.eps, norm.weight)))
            setup = self.setup(projected, attention) if cache is None else cache.setup
            queries, scales, planes = attention.prepare(projected, setup.weights)
            past = [] if cache is None else cache.planes
            output = attention.attend(queries, scales, planes + past, self.table)
            hidden = self.output(output, residual=hidden, bias=setup.bias)
            norm = self.feed_forward_norm
            inner = self.gate_up(quantize(hidden, rms_norm=(norm.eps, norm.weight)))
            return self.down(inner, residual=hidden), Int8Cache(planes, setup)


class Int8Head(nn.Module):
    """FlashDecoder.spatial_projection: [1, tokens, C] -> their pixels [1, tokens, 3 * 16 *
    16] in FP16."""

    def __init__(self, layers):
        super().__init__()
        expand, _, project = layers  # with SiLU between them
        self.expand = Int8Linear(expand, silu=True, chunked=True)
        self.project = Int8Linear(project)

    def forward(self, hidden):
        return self.project(self.expand(quantize(hidden))._replace(dtype=torch.float16))
