# Added in this fork (2026-12-24). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE). Adapted from the RelayVSR fork's
# refvsr_inference/models/flash/_tile_attention_triton.py (Apache License 2.0).
"""INT8 inference of FlashDecoder's transformer blocks (``--decoder-precision int8``).

INT8 linear layers with the RMSNorms, SwiGLU and residuals fused into them, and INT8 local
attention. The trained attention centres a window of 24x24 tokens on every query, so a
program has to read the union of its queries' windows and mask it. The temporal refinement
skips that: all the queries of a tile attend to the 24x24 tokens around the tile, and every
second block moves its tiles by half their size, so that their edges do not add up.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch import nn

from ...kernels.int8_linear import Chunked, Int8Linear, Int8SwiGLU, quantize
from ...kernels.int8_qkv import Int8QKV


@triton.jit(do_not_specialize=["HEIGHT", "WIDTH", "SHIFT"])
def _attend(
    Q, Q_SCALE, K0, K0_SCALE, V0, K1, K1_SCALE, V1, OUT, OUT_SCALE, HEIGHT, WIDTH, SHIFT,
    FRAMES: tl.constexpr, FIRST: tl.constexpr,
    HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, COLS: tl.constexpr, REACH_Y: tl.constexpr, REACH_X: tl.constexpr,
    BH: tl.constexpr, BW: tl.constexpr, BT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    EXACT: tl.constexpr,
):  # fmt: skip
    """FRAMES query frames, which see the frames FIRST.. of two groups: the previous
    one's (K0, V0) and their own (K1, V1)."""
    n = HEIGHT * WIDTH
    head = tl.program_id(2)
    kv_head = head // (HQ // HK)
    tiles_x = tl.cdiv(WIDTH + SHIFT * (BW // 2), BW)
    # In half tiles: the compiler then knows the origin's alignment.
    tile_y = (2 * tl.program_id(0) - SHIFT) * (BH // 2)
    tile_x = (2 * (tl.program_id(1) % tiles_x) - SHIFT) * (BW // 2)
    index = tl.arange(0, BM)
    qt = tl.program_id(1) // tiles_x * BT + index // (BH * BW)
    qy, qx = tile_y + index // BW % BH, tile_x + index % BW
    valid_q = (qy >= 0) & (qy < HEIGHT) & (qx >= 0) & (qx < WIDTH)
    qi = tl.where(valid_q, (head * FRAMES + qt) * n + qy * WIDTH + qx, 0)
    d = tl.arange(0, D)
    q = tl.load(Q + qi[:, None] * D + d[None, :], valid_q[:, None], 0)
    softmax_scale: tl.constexpr = D**-0.5 * 1.4426950408889634  # for exp2
    q_scale = tl.load(Q_SCALE + qi, valid_q, 0.0) * softmax_scale
    acc = tl.full((BM, D), 0, tl.float32)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.full((BM,), 0, tl.float32)
    top, left = tile_y - REACH_Y, tile_x - REACH_X
    # Only the blocks with rows inside the frame.
    first_block = (tl.maximum(-top, 0) * COLS) // BN
    last_block = tl.cdiv(tl.minimum(ROWS, HEIGHT - top) * COLS, BN)
    for plane in tl.static_range(FIRST, 2 * FRAMES):
        if plane < FRAMES:
            k_base, s_base, v_base = K0, K0_SCALE, V0
        else:
            k_base, s_base, v_base = K1, K1_SCALE, V1
        first_token = (kv_head * FRAMES + plane % FRAMES) * n
        for block in range(first_block, last_block):
            p = block * BN + tl.arange(0, BN)
            ky, kx = top + p // COLS, left + p % COLS
            valid_k = (p < ROWS * COLS) & (ky >= 0) & (ky < HEIGHT) & (kx >= 0) & (kx < WIDTH)
            ki = tl.where(valid_k, first_token + ky * WIDTH + kx, 0)
            k = tl.load(k_base + ki[None, :] * D + d[:, None], valid_k[None, :], 0)
            k_scale = tl.load(s_base + ki, valid_k, 0.0)
            # One scale per token: the integer dot products are exact.
            scores = tl.dot(q, k, out_dtype=tl.int32).to(tl.float32)
            scores = scores * (q_scale[:, None] * k_scale[None, :])
            allowed = valid_k[None, :]
            if EXACT:
                dy, dx = ky[None, :] - qy[:, None], kx[None, :] - qx[:, None]
                allowed = allowed & (dy >= -REACH_Y) & (dy < REACH_Y)
                allowed = allowed & (dx >= -REACH_X) & (dx < REACH_X)
            scores = tl.where(allowed, scores, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(scores, 1))
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            probabilities = tl.exp2(scores - safe_max[:, None])
            correction = tl.exp2(maximum - safe_max)
            v = tl.load(v_base + ki[:, None] * D + d[None, :], valid_k[:, None], 0)
            # FP16 sums within a block of keys, FP32 across blocks.
            acc = acc * correction[:, None] + tl.dot(
                probabilities.to(tl.float16), v, out_dtype=tl.float16
            ).to(tl.float32)
            denominator = denominator * correction + tl.sum(probabilities, 1)
            maximum = new_max
    result = acc / tl.where(denominator > 0, denominator, 1.0)[:, None]
    scale = tl.maximum(tl.max(tl.abs(result), 1), 1e-12) / 127.0
    result = result * (1.0 / scale)[:, None]
    result = tl.where(result >= 0, result + 0.5, result - 0.5)  # half away from zero
    tl.store(OUT_SCALE + qi, scale, valid_q)
    tl.store(OUT + qi[:, None] * D + d[None, :], result.to(tl.int8), valid_q[:, None])


@dataclass(frozen=True)
class Int8Cache:
    """A group of frames' keys, rotated to their place in the video (INT8 [Hk, T, D] and
    a scale per token, less the video's mean key [Hk, D]), and values (FP16)."""

    key: torch.Tensor
    scale: torch.Tensor
    value: torch.Tensor
    mean: torch.Tensor


# (tile height, width, frames), (rows, columns read around the tile), EXACT, keys per step,
# warps, by the frames per step: one latent frame in the backbone, whose output is far more
# sensitive to the window, and groups of four frames in the temporal refinement, which
# takes most of the time.
TILES = {
    1: ((8, 8, 1), (12, 12), True, 64, 4),
    4: ((8, 8, 4), (8, 8), False, 64, 8),
}


class Int8Block(nn.Module):
    """A _StreamingTransformerBlock on CUDA with INT8 weights and activations."""

    def __init__(self, block, *, frames, shifted):
        super().__init__()
        attention, feed_forward = block.attention, block.feed_forward
        self.heads, self.groups = attention.num_heads, attention.num_kv_groups
        self.dim = attention.head_dim
        self.frames, self.shifted = frames, shifted
        self.attention_norm, self.feed_forward_norm = block.attention_norm, block.feed_forward_norm
        self.prepare = Int8QKV(
            self.heads, self.groups, self.dim,
            (None, attention.key_norm, attention.value_norm), (8, 12),
        )  # fmt: skip
        self.qkv = Int8Linear(attention.query, attention.key, attention.value)
        self.output = Int8Linear(attention.output)
        self.gate_up = Int8SwiGLU(feed_forward.gate, feed_forward.up)
        self.down = Int8Linear(feed_forward.down)

    def _attention(self, hidden, cache, tables, height, width):
        norm = self.attention_norm
        projected = self.qkv(quantize(hidden, rms_norm=(norm.eps, norm.weight)))
        tokens, dim, device = hidden.shape[1], self.dim, hidden.device
        geometry = (self.frames, height, width)
        if cache is None:
            mean = self.prepare.mean_key(projected, tables, *geometry)
        else:
            mean = cache.mean

        def storage(heads, dtype=torch.int8):
            return torch.empty((heads, tokens, dim), dtype=dtype, device=device)

        def scales(heads):
            return torch.empty((heads, tokens), dtype=torch.float32, device=device)

        key, key_scale = storage(self.groups), scales(self.groups)
        value = storage(self.groups, torch.float16)
        plane = height * width
        query, query_scale = self.prepare(
            projected, tables, mean, *geometry, (key, key_scale), value,
            plane * dim, plane, plane * dim, tokens,
        )  # fmt: skip
        new = Int8Cache(key, key_scale, value, mean)
        old = new if cache is None else cache
        output, output_scale = storage(self.heads), scales(self.heads)
        (bh, bw, bt), (reach_y, reach_x), exact, keys, warps = TILES[self.frames]
        shift = int(self.shifted and not exact)
        grid = (
            triton.cdiv(height + shift * (bh // 2), bh),
            triton.cdiv(width + shift * (bw // 2), bw) * (self.frames // bt),
            self.heads,
        )
        _attend[grid](
            query, query_scale, old.key, old.scale, old.value, key, key_scale, value,
            output, output_scale, height, width, shift,
            FRAMES=self.frames, FIRST=self.frames if cache is None else 0,
            HQ=self.heads, HK=self.groups, D=dim,
            ROWS=bh + 2 * reach_y, COLS=bw + 2 * reach_x, REACH_Y=reach_y, REACH_X=reach_x,
            BH=bh, BW=bw, BT=bt, BM=bh * bw * bt, BN=keys, EXACT=exact,
            num_warps=warps, num_stages=2,
        )  # fmt: skip
        return self.output(Chunked.heads(output, output_scale), residual=hidden), new

    def forward(self, hidden, cache, tables, height, width):
        """hidden: contiguous BF16 [1, T, C]; tables: RoPE's, see rope_tables."""
        with torch.cuda.device(hidden.device):
            hidden, cache = self._attention(hidden, cache, tables, height, width)
            norm = self.feed_forward_norm
            inner = self.gate_up(quantize(hidden, rms_norm=(norm.eps, norm.weight)))
            return self.down(inner, residual=hidden), cache
