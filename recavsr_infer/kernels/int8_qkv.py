# Added in this fork (2026-12-24). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE). Adapted from the RelayVSR fork's
# refvsr_inference/models/flash/_tile_attention_triton.py (Apache License 2.0).
"""Queries, keys and values for the INT8 attention kernels from the output of the layer
that projects them: normalization, rotary embedding (RoPE) and quantization, with a scale
per token and head, in one kernel.

Two changes that leave the attention as it is keep the error of INT8 keys low. A part
common to all keys adds the same to every score of a query, which softmax ignores, and it
is most of a key: the mean of the video's first keys is taken away. And the keys are
divided, the queries multiplied, by the magnitudes of their channels, as the key norm's
weight tells them (the same for both channels of a pair that RoPE turns).

Queries and keys are turned to their place in the video. Only distances matter to the
attention, so a cached key need not be turned again when the window moves on.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import nn

_TOKENS = 64  # per program


@triton.jit
def _pairs(pointer, valid, BT: tl.constexpr, HALF: tl.constexpr):
    """[BT, 2 * HALF] values as FP32 (even, odd) channels."""
    x = tl.load(pointer[:, None] + tl.arange(0, 2 * HALF)[None, :], valid[:, None], 0.0)
    return tl.split(tl.reshape(x.to(tl.float32), (BT, HALF, 2)))


@triton.jit
def _inverse_rms(source, valid, eps, HEADS: tl.constexpr, BT: tl.constexpr, HALF: tl.constexpr):
    """1 / RMS of the HEADS * 2 * HALF values at each of ``source`` [BT]."""
    total = tl.zeros([BT], dtype=tl.float32)
    for _ in range(0, HEADS):
        even, odd = _pairs(source, valid, BT, HALF)
        total += tl.sum(even * even, 1) + tl.sum(odd * odd, 1)
        source += 2 * HALF
    return tl.rsqrt(total / (HEADS * 2 * HALF) + eps)


@triton.jit
def _weigh(even, odd, WEIGHT, inverse, HALF: tl.constexpr):
    """Times WEIGHT [2 * HALF] and the tokens' ``inverse``."""
    channel = 2 * tl.arange(0, HALF)
    even_weight = tl.load(WEIGHT + channel)[None, :]
    odd_weight = tl.load(WEIGHT + channel + 1)[None, :]
    return even * inverse[:, None] * even_weight, odd * inverse[:, None] * odd_weight


@triton.jit
def _quantize_store(x, y, OUT, SCALE, valid, BT: tl.constexpr, HALF: tl.constexpr):
    """Even and odd channels x, y as INT8 rows at OUT [BT], their scales at SCALE [BT]."""
    scale = tl.maximum(tl.maximum(tl.max(tl.abs(x), 1), tl.max(tl.abs(y), 1)), 1e-12) / 127.0
    values = tl.reshape(tl.join(x, y), (BT, 2 * HALF)) * (1.0 / scale)[:, None]
    values = tl.where(values >= 0, values + 0.5, values - 0.5)  # half away from zero
    target = OUT[:, None] + tl.arange(0, 2 * HALF)[None, :]
    tl.store(target, values.to(tl.int8), valid[:, None])
    tl.store(SCALE, scale, valid)


@triton.jit(do_not_specialize=["T", "HEIGHT", "WIDTH", "FRAMES"])
def _prepare(
    P, COS, SIN, Q_WEIGHT, K_WEIGHT, K_MEAN, V_WEIGHT, Q, Q_SCALE, K, K_SCALE, V,
    T, FRAMES, HEIGHT, WIDTH, q_eps, k_eps, v_eps,
    k_frame_stride, scale_frame_stride, v_frame_stride, head_tokens,
    Q_NORM: tl.constexpr, V_NORM: tl.constexpr, JOINT: tl.constexpr,
    HQ: tl.constexpr, HK: tl.constexpr, HALF: tl.constexpr,
    TEMPORAL: tl.constexpr, SPATIAL: tl.constexpr, BT: tl.constexpr,
):  # fmt: skip
    """JOINT: the norms take all heads together, and have a weight for each."""
    D: tl.constexpr = 2 * HALF
    t = (tl.program_id(0) * BT + tl.arange(0, BT)).to(tl.int64)
    valid = t < T
    i = tl.arange(0, HALF)[None, :]
    frame, spot = t // (HEIGHT * WIDTH), t % (HEIGHT * WIDTH)
    # A pair of channels turns with the token's frame, row or column.
    line = tl.where(
        i < TEMPORAL, frame[:, None],
        tl.where(
            i < TEMPORAL + SPATIAL, FRAMES + (spot // WIDTH)[:, None],
            FRAMES + HEIGHT + (spot % WIDTH)[:, None],
        ),
    )  # fmt: skip
    cosine = tl.load(COS + line * HALF + i, valid[:, None], 0.0)
    sine = tl.load(SIN + line * HALF + i, valid[:, None], 0.0)
    source = P + t * ((HQ + 2 * HK) * D)
    row = t
    inverse = tl.full((BT,), 1.0, tl.float32)
    if Q_NORM and JOINT:
        inverse = _inverse_rms(source, valid, q_eps, HQ, BT, HALF)
    for _ in range(0, HQ):
        if Q_NORM and not JOINT:
            inverse = _inverse_rms(source, valid, q_eps, 1, BT, HALF)
        even, odd = _pairs(source, valid, BT, HALF)
        even, odd = _weigh(even, odd, Q_WEIGHT, inverse, HALF)
        x = even * cosine - odd * sine
        y = even * sine + odd * cosine
        _quantize_store(x, y, Q + row * D, Q_SCALE + row, valid, BT, HALF)
        source += D
        row += T
        if JOINT:
            Q_WEIGHT += D
    row = spot
    mean = K_MEAN + 2 * tl.arange(0, HALF)
    if JOINT:
        inverse = _inverse_rms(source, valid, k_eps, HK, BT, HALF)
    for _ in range(0, HK):
        if not JOINT:
            inverse = _inverse_rms(source, valid, k_eps, 1, BT, HALF)
        even, odd = _pairs(source, valid, BT, HALF)
        even, odd = _weigh(even, odd, K_WEIGHT, inverse, HALF)
        x = even * cosine - odd * sine - tl.load(mean)[None, :]
        y = even * sine + odd * cosine - tl.load(mean + 1)[None, :]
        _quantize_store(
            x, y, K + frame * k_frame_stride + row * D,
            K_SCALE + frame * scale_frame_stride + row, valid, BT, HALF,
        )  # fmt: skip
        source += D
        row += head_tokens
        mean += D
        if JOINT:
            K_WEIGHT += D
    row = spot
    for _ in range(0, HK):
        even, odd = _pairs(source, valid, BT, HALF)
        if V_NORM:
            inverse = _inverse_rms(source, valid, v_eps, 1, BT, HALF)
            even, odd = _weigh(even, odd, V_WEIGHT, inverse, HALF)
        target = V + frame * v_frame_stride + row * D
        tl.store(
            target[:, None] + tl.arange(0, D)[None, :],
            tl.reshape(tl.join(even, odd), (BT, D)).to(tl.float16), valid[:, None],
        )  # fmt: skip
        source += D
        row += head_tokens


def rope_tables(frequencies, first_frame, frames, height, width, half):
    """(cosines, sines) [frames + height + width, half]: a row per frame from
    ``first_frame`` on, per row and per column of the frame. ``frequencies`` are those of
    the pairs of channels that turn with the frame, the row and the column."""
    starts, counts = (first_frame, 0, 0), (frames, height, width)
    rows, column = [], 0
    for part, start, count in zip(frequencies, starts, counts):
        angles = torch.zeros((count, half), dtype=torch.float64, device=part.device)
        positions = torch.arange(start, start + count, device=part.device).double()
        end = column + part.numel()
        angles[:, column:end] = positions[:, None] * part.double()
        column = end
        rows.append(angles)
    angles = torch.cat(rows)
    return angles.cos().float(), angles.sin().float()


class Int8QKV(nn.Module):
    """[1, T, (heads + 2 * groups) * dim] projections -> queries, keys and values.
    ``norms`` are the queries', keys' and values' RMSNorm (None: none), of a head's
    channels, or for queries and keys of all heads' together; ``pairs`` how many pairs of
    channels turn with the frame, and with the row (the rest: with the column)."""

    def __init__(self, heads, groups, dim, norms, pairs):
        super().__init__()
        self.heads, self.groups, self.dim, self.pairs = heads, groups, dim, pairs
        query, key, value = norms
        weight = key.weight.detach().float().contiguous()
        self.joint = weight.numel() > dim
        if self.joint and (groups != heads or query is None or value is not None):
            raise ValueError("Unsupported norms for the INT8 attention.")
        factor = weight.view(-1, dim // 2, 2).square().sum(-1).sqrt().clamp(min=1e-6)
        factor = factor / factor.log().mean(-1, keepdim=True).exp()
        factor = factor.repeat_interleave(2, dim=-1).flatten()
        self.register_buffer("key_weight", weight / factor)
        self.register_buffer("query_weight", factor if query is None else query.weight * factor)
        self.register_buffer("value_weight", None if value is None else value.weight.float())
        self.eps = [0.0 if norm is None else norm.eps for norm in norms]

    def mean_key(self, projected, tables, frames, height, width):
        """The keys' mean [groups, dim], for ``forward``."""
        dim, start = self.dim, self.heads * self.dim
        key = projected[0, :, start : start + self.groups * dim]
        tokens = key.shape[0]
        token = torch.arange(tokens, device=key.device)
        spot = token % (height * width)
        lines = (
            token // (height * width), frames + spot // width, frames + height + spot % width
        )  # fmt: skip
        first, second = self.pairs[0], sum(self.pairs)
        cosine, sine = (
            torch.cat([
                table[line, start:stop]
                for line, start, stop in zip(lines, (0, first, second), (first, second, dim // 2))
            ], 1)
            for table in tables
        )  # fmt: skip
        inverse, means = None, []
        for index, part in enumerate(key.split(dim, 1)):  # by head, for the memory
            part = part.float()
            if self.joint:
                if inverse is None:
                    total = sum(x.float().square().sum(1) for x in key.split(dim, 1))
                    inverse = (total / key.shape[1] + self.eps[1]).rsqrt()
                weight = self.key_weight[index * dim : (index + 1) * dim]
            else:
                inverse = (part.square().mean(1) + self.eps[1]).rsqrt()
                weight = self.key_weight
            part = part * inverse[:, None] * weight
            even, odd = part[:, 0::2], part[:, 1::2]
            x, y = even * cosine - odd * sine, even * sine + odd * cosine
            means.append(torch.stack((x.mean(0), y.mean(0)), -1).flatten())
        return torch.stack(means)

    def forward(self, projected, tables, mean, frames, height, width, key, value, *strides):
        """(queries INT8 [heads, T, dim], their scales [heads, T]). The keys and values
        go to ``key`` = (INT8, scales) and ``value`` (FP16). ``strides``: from a frame to
        the next in the three, in elements, and from a head to the next, in tokens."""
        tokens, device = projected.shape[1], projected.device
        query = torch.empty((self.heads, tokens, self.dim), dtype=torch.int8, device=device)
        scale = torch.empty((self.heads, tokens), dtype=torch.float32, device=device)
        _prepare[(triton.cdiv(tokens, _TOKENS),)](
            projected, *tables, self.query_weight, self.key_weight, mean,
            self.key_weight if self.value_weight is None else self.value_weight,
            query, scale, *key, value, tokens, frames, height, width, *self.eps, *strides,
            Q_NORM=self.eps[0] > 0, V_NORM=self.value_weight is not None, JOINT=self.joint,
            HQ=self.heads, HK=self.groups, HALF=self.dim // 2,
            TEMPORAL=self.pairs[0], SPATIAL=self.pairs[1], BT=_TOKENS, num_warps=4,
        )  # fmt: skip
        return query, scale
