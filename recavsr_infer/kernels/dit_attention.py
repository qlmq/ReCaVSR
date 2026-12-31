# Added in this fork (2026-12-31). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE). Adapted from the RelayVSR fork's
# refvsr_inference/models/wan/_tile_kernels.py (Apache License 2.0).
"""The DiT's attention in INT8 (``--dit-attention int8``), see window_attention.py.

The 8x8 queries of a tile, in both latent frames of a chunk, read the same keys: of the 1536
tokens that are in the window of at least one (for the trained window of 22x40) the 1088 that
get the most attention. A query sees what its own window has of them, so that only queries at
a tile's edge lack a part: 1% of the attention at 1080p, 2% at 4K.

``cross_attend`` (cross_attention.cu) is the cross-attention with the fixed prompt (see
PromptKV): of its 512 tokens, 450 are padding with the same key and value, which one key
stands for.
"""

from __future__ import annotations

import math
from functools import cache

import torch
import torch.nn.functional as F
from torch import nn

from .nvrtc import LATER, stream
from .window_attention import STRIP, UNIT, Weights, WindowAttention, tile_row

HEADS, HEAD = 24, 128  # attention heads and their channels
KEYS = 64  # of the cross-attention
PLANES = 8  # KV planes that a query sees, at most
TILE = 4  # strips of queries


def _windows(strip, size, window):
    """(first, stop) of the ``window`` tokens inside the frame of ``size`` that the model was
    trained to see from each query of a strip."""
    window = min(window, size)
    return [
        (low, low + window)
        for query in range(STRIP * strip, STRIP * (strip + 1))
        for low in [max(min(query - window // 2, size - window), 0)]
    ]


def _attention(size, window):
    """[strip of queries][strip of keys]: how much attention goes there, in one direction of
    a frame. It fades with the distance, but not to nothing (as measured)."""
    at = torch.arange(-(-size // STRIP) * STRIP)
    window = min(window, size)
    low = (at - window // 2).clamp(0, size - window)[:, None]
    seen = (at >= low) & (at < low + window) & (at[:, None] < size)
    share = seen * (1 + 3.3 / (1 + ((at - at[:, None]).double() / 1.5).square()))
    return share.view(-1, STRIP, len(at) // STRIP, STRIP).sum((1, 3))


@cache
def _sees(strip, first, count, size, window):
    """Whether all queries of ``strip`` see all tokens of ``count`` strips from ``first`` on."""
    low, high = zip(*_windows(strip, size, window))
    return max(low) <= STRIP * first and STRIP * (first + count) <= min(high)


def tile_strips(window):
    """How many strips of keys a tile reads: the window with half a tile around it."""
    return max(math.prod(size + STRIP for size in window) // STRIP**2 // UNIT * UNIT, 2 * TILE)


def tile_table(height, width, window):
    """TILES of attention.cu for a grid of tokens."""
    rows, columns = -(-height // STRIP), -(-width // STRIP)
    # Tiles of 2 x 2 strips, in bands of two rows of strips (the last one may have one or
    # three); what is left of the bands at the right shares tiles.
    bands = [range(y, y + 2) for y in range(0, rows - 1, 2)] or [range(1)]
    if rows % 2 and rows > 1:
        bands[-1] = range(rows - 3, rows)
    tiles, rest = [], []
    for band in bands:
        path = [(y, x) for x in range(columns) for y in (band if x % 2 else reversed(band))]
        whole = len(path) // TILE * TILE
        tiles += [path[i : i + TILE] for i in range(0, whole, TILE)]
        rest += path[whole:]
    tiles += [rest[i : i + TILE] for i in range(0, len(rest), TILE)]

    def sees(query, pair):
        return _sees(query[0], pair[0], 1, height, window[0]) and _sees(
            query[1], pair[1], 2, width, window[1]
        )

    down, across = _attention(height, window[0]), _attention(width, window[1])
    table = []
    for tile in tiles:
        ys, xs = map(list, zip(*tile))
        share = (down[ys, :, None] * across[xs, None]).sum(0)
        share[ys, xs] += 1e6  # its own strips in any case
        share = (share + F.pad(share[:, 1:], (0, 1))).round(decimals=3).tolist()  # of pairs
        choices = []
        for first in (0, 1):  # the pairs begin at even or at odd columns
            pairs = [(share[y][x], y, x) for y in range(rows) for x in range(first, columns, 2)]
            choices.append(sorted(pairs, reverse=True)[: tile_strips(window) // 2])
        best = max(choices, key=lambda pairs: sum(pair[0] for pair in pairs))
        pairs = [(y, x) for seen, y, x in best if seen]
        corner = min(y for y, _ in pairs), min(x for _, x in pairs)
        table.append(tile_row(tile, TILE, pairs, corner, (rows, columns), sees))
    return table


class HeadNorms(nn.Module):
    """The RMSNorms of a block's queries and keys, of all heads together. The keys are
    divided, the queries multiplied, by the magnitudes of their channels, as the key norm's
    weight tells them (the same for both channels of a pair that the rotary embedding
    turns), which keeps the error of INT8 keys low."""

    def __init__(self, query, key):
        super().__init__()
        weight = key.weight.detach().float().contiguous()
        factor = weight.view(HEADS, HEAD // 2, 2).square().sum(-1).sqrt().clamp(min=1e-6)
        factor = factor / factor.log().mean(-1, keepdim=True).exp()
        factor = factor.repeat_interleave(2, dim=-1).flatten()
        self.register_buffer("key_weight", weight / factor)
        self.register_buffer("query_weight", query.weight.detach().float() * factor)
        self.mean = None  # of the video's first keys, as ``prepare`` turns them


class PromptKV(nn.Module):
    """What the cross-attention of a block needs of the prompt, from its keys and values
    [1, N, HEADS, HEAD]: the keys as ``cross_attend`` takes them, with the weight of the
    queries' RMSNorm. The values go into the layer after the attention, which then takes
    the softmax [.., HEADS * KEYS] itself, half as wide: the weight of ``attention.to_out[0]``
    becomes weight @ values. They are relative to the last key's, as the softmax sums to 1."""

    def __init__(self, key, value, attention):
        super().__init__()
        key, value = key[0], value[0]
        same = ((key == key[-1]) & (value == value[-1])).all(-1).all(-1)
        padding = int(same.flip(0).long().cumprod(0).sum())  # tokens at the end that are the same
        count, device = len(key) - padding, key.device
        if count >= KEYS:
            raise ValueError(f"INT8 attention takes prompts of up to {KEYS - 1} tokens.")
        bias = torch.full((KEYS,), -1e6, device=device)
        bias[:count], bias[-1] = 0, math.log2(padding)
        self.register_buffer("bias", bias)
        used = [*range(count), *[-1] * (KEYS - count)]
        key, value = key[used], value[used].double()
        self.eps = attention.norm_q.eps
        weight = attention.norm_q.weight.detach().float().view(HEADS, HEAD)
        key = key.float() * weight * (math.log2(math.e) / math.sqrt(HEAD))  # exponents of 2
        key = key.to(torch.bfloat16).transpose(0, 1)
        # The lanes of cross_attend take the channels of a key in this order; pieces of 16
        # bytes are shuffled as by place() in common.cu.
        lanes, two = range(4), range(2)
        order = [8 * j + 4 * s + 2 * b + e for s in two for b in two for j in lanes for e in two]
        key = key[..., [32 * g + c for g in lanes for c in order]]
        key = key.unflatten(-1, (2, 8, 8)).transpose(1, 2)  # [HEADS, 2, KEYS, 8 pieces of 8]
        row = torch.arange(KEYS, device=device)[:, None]
        key = key[..., row, torch.arange(8, device=device) ^ row % 8, :]
        self.register_buffer("key", key.contiguous())
        layer = attention.to_out[0]
        weight = layer.weight.double().unflatten(1, (HEADS, HEAD))
        moved = torch.einsum("chd,khd->chk", weight, value - value[-1])
        # Both factors of the INT8 product take half of a key's magnitude (in dB).
        sizes = moved.square().mean(0).sqrt()
        sizes = (sizes / sizes.max()).sqrt()
        self.register_buffer("sizes", sizes.float())
        moved = moved / sizes.clamp(min=1e-9)
        moved = moved[..., [8 * g + 2 * j + e for j in lanes for g in range(KEYS // 8) for e in two]]
        rest = layer.bias + torch.einsum("chd,hd->c", weight, value[-1])
        for name, values in (("weight", moved.flatten(1)), ("bias", rest)):
            values = values.to(layer.weight.dtype)
            setattr(layer, name, nn.Parameter(values, requires_grad=False))
        layer.in_features = HEADS * KEYS


class TileAttention(WindowAttention):
    """For one grid of tokens [height, width] and one window; ``eps`` of the RMSNorms of
    queries and keys, ``pairs`` as in WindowAttention."""

    def __init__(self, height, width, window, pairs, eps, device):
        super().__init__(
            height, width, device, heads=HEADS, kv_heads=HEADS, dim=HEAD, joint=True,
            eps=(*eps, 0.0), pairs=pairs, tables=[tile_table(height, width, window)], tile=TILE,
            strips=tile_strips(window), planes=PLANES, together=(1, 2), window=window, whole=True,
            files=("cross_attention.cu",), KEYS=KEYS,
        )  # fmt: skip

    def mean_key(self, projected, squares, norms):
        """The mean [HEADS, HEAD] of the keys that ``prepare`` turns."""
        inverse = (squares[:, HEADS : 2 * HEADS].sum(1) / (HEADS * HEAD) + self.eps[1]).rsqrt()
        keys = projected.view(-1, 3, HEADS, HEAD // 2, 2)[:, 1]
        turns = self.angles.view(-1, HEAD // 2, 2) * (inverse / len(keys))[:, None, None]
        sums = torch.cat([  # the even and odd channels by the cosines and sines
            torch.einsum("thpi,tpj->hpij", some.float(), turns)
            for some in keys.split(4, dim=1)  # a few heads at a time, for the memory
        ])  # fmt: skip
        sums = sums * norms.key_weight.view(HEADS, HEAD // 2, 2, 1)
        x, y = sums[..., 0, 0] - sums[..., 1, 1], sums[..., 0, 1] + sums[..., 1, 0]
        return torch.stack((x, y), -1).flatten(1)

    def prepare(self, projected, squares, norms):
        """As WindowAttention.prepare, with a block's HeadNorms."""
        if norms.mean is None:
            norms.mean = self.mean_key(projected, squares, norms)
        weights = Weights(norms.query_weight, norms.key_weight, norms.mean)
        return super().prepare(projected, weights, squares)

    def cross(self, projected, squares, prompt):
        """What a PromptKV's output layer takes, as a Chunked, from the queries' linear layer
        [1, tokens, HEADS * HEAD] in BF16 and the sums of its squares [tokens, HEADS]."""
        output, scales = self._output(KEYS)
        tokens = len(output)
        parts = min(-(-tokens // 16), max(1, round(3 * self.processors / HEADS)))
        launch = self._launch(
            "cross_attend", (parts, HEADS), 8 * 32,
            (LATER, LATER, LATER, LATER, LATER, LATER, LATER, prompt.eps, tokens),
        )  # fmt: skip
        launch(
            stream(), projected, squares, prompt.key, prompt.bias, prompt.sizes, output, scales
        )
        return self._chunked(output, scales)


def squares_of(projected):
    """The sums of the squares of every HEAD channels [tokens, -1] of [1, tokens, channels],
    where the linear layer does not give them."""
    heads = projected[0].unflatten(1, (-1, HEAD))
    return torch.linalg.vector_norm(heads, dim=-1, dtype=torch.float32).square()
