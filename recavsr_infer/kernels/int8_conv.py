# Added in this fork (2026-12-24). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE).
"""INT8 streaming projection of the LQ frames (``--lq-proj int8``).

The two causal convolutions of LQ4xProj (kernel 4x3x3) as matrix products over tokens
[frame, row, column] of channels: a Triton program gathers its outputs' input tokens for
one kernel position after the other. The first convolution's input is the 8-bit frames
themselves, so its INT8 values are exact and the whole sum stays in INT32; the second
one's has a scale per token, and its sums turn to FP32 after every step.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import nn

from .int8_linear import Int8Linear, quantize

# (BM, BN, BK, warps, stages), the fastest on an RTX 4070 Ti Super.
_PIXELS = (256, 128, 128, 8, 3)
_TOKENS = (128, 64, 128, 4, 3)
_GROUP = 8


@triton.jit(do_not_specialize=["M", "FIRST", "HEIGHT", "WIDTH"])
def _convolve(
    A, A_SCALE, B, B_SCALE, OFFSET, BIAS, OUT, M, N, FIRST, HEIGHT, WIDTH,
    PIXELS: tl.constexpr, STRIDE: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
):  # fmt: skip
    """OUT[M, N] from tokens A [frame, HEIGHT, WIDTH, C]. The temporal stride is 2; the
    kernel of the first output starts at frame FIRST, and frame 0 stands for those before
    it. PIXELS: a value s of A is (s + 0.5) / 127.5; B_SCALE includes the divisor, and
    OFFSET [row case, column case, N] is what the 0.5 adds, by the edge the output is at."""
    pid = tl.program_id(0)
    tiles_m = tl.cdiv(M, BM)
    tiles_n = tl.cdiv(N, BN)
    per_group = GROUP * tiles_n
    first_m = (pid // per_group) * GROUP
    group_m = min(tiles_m - first_m, GROUP)
    rows = (first_m + (pid % per_group) % group_m) * BM + tl.arange(0, BM)
    columns = (pid % per_group) // group_m * BN + tl.arange(0, BN)
    depth = tl.arange(0, BK)
    row_valid = rows < M
    out_height, out_width = HEIGHT // STRIDE, WIDTH // STRIDE
    frame = FIRST + 2 * (rows // (out_height * out_width))
    top = rows // out_width % out_height * STRIDE - 1
    left = rows % out_width * STRIDE - 1
    b_pointer = B + columns.to(tl.int64)[:, None] * (36 * C) + depth[None, :]
    if PIXELS:
        total = tl.zeros([BM, BN], dtype=tl.int32)
    else:
        total = tl.zeros([BM, BN], dtype=tl.float32)
    STEPS: tl.constexpr = C // BK
    for step in range(0, 36 * STEPS):
        position = step // STEPS  # in the kernel: 4 frames, 3 rows, 3 columns
        row = top + position // 3 % 3
        column = left + position % 3
        valid = row_valid & (row >= 0) & (row < HEIGHT) & (column >= 0) & (column < WIDTH)
        token = (tl.maximum(frame + position // 9, 0) * HEIGHT + row) * WIDTH + column
        token = tl.where(valid, token, 0).to(tl.int64)
        a_pointer = A + token[:, None] * C + step % STEPS * BK + depth[None, :]
        if PIXELS:
            a = tl.load(a_pointer, mask=valid[:, None], other=0)
            total = tl.dot(a, tl.trans(tl.load(b_pointer)), total, out_dtype=tl.int32)
        else:
            part = tl.dot(tl.load(a_pointer), tl.trans(tl.load(b_pointer)), out_dtype=tl.int32)
            scale = tl.load(A_SCALE + token, mask=valid, other=0.0)
            total += part.to(tl.float32) * scale[:, None]
        b_pointer += BK
    y = total.to(tl.float32) * tl.load(B_SCALE + columns)[None, :]
    if PIXELS:
        case = 3 * tl.where(top < 0, 0, tl.where(top + 2 >= HEIGHT, 2, 1))
        case += tl.where(left < 0, 0, tl.where(left + 2 >= WIDTH, 2, 1))
        y += tl.load(OFFSET + case[:, None] * N + columns[None, :])
    y += tl.load(BIAS + columns).to(tl.float32)[None, :]
    offsets = rows.to(tl.int64)[:, None] * N + columns[None, :]
    tl.store(OUT + offsets, y.to(OUT.dtype.element_ty), mask=row_valid[:, None])


class _State:
    """What a convolution keeps of the past: its last three input frames."""

    def __init__(self):
        self.values = self.scales = None
        self.seen = 0


class Int8CausalConv(nn.Module):
    """A CUDA CausalConv3d on tokens, with INT8 weights."""

    def __init__(self, conv, *, pixels):
        super().__init__()
        self.outputs, self.channels, *kernel = conv.weight.shape
        self.pixels, self.stride = pixels, conv.stride[1]
        self.config = _PIXELS if pixels else _TOKENS
        _, block_n, block_k, *_ = self.config
        if (
            kernel != [4, 3, 3] or conv.stride[0] != 2
            or self.channels % block_k or self.outputs % block_n
        ):  # fmt: skip
            raise ValueError("Unexpected convolution for the INT8 LQ projection.")
        weight = conv.weight.flatten(2).transpose(1, 2).flatten(1)  # [N, position, C]
        values, scales, _, _ = quantize(weight)
        offset = None
        if pixels:
            scales = scales / 127.5
            sums = conv.weight.float().sum((1, 2)) * (0.5 / 127.5)  # [N, row, column]
            inside = (slice(1, 3), slice(0, 3), slice(0, 2))  # first, middle, last
            offset = torch.stack([sums[:, y, x].sum((1, 2)) for y in inside for x in inside])
        self.register_buffer("weight", values)
        self.register_buffer("weight_scale", scales)
        self.register_buffer("offset", offset)
        self.register_buffer("bias", conv.bias.detach().clone())

    def forward(self, values, scales, state, height, width):
        """BF16 [outputs, N] for new frames of INT8 tokens [frames * height * width, C]."""
        plane = height * width
        frames = values.shape[0] // plane
        seen, state.seen = state.seen, state.seen + frames
        first = seen + seen % 2  # the first new frame an output ends at
        count = (state.seen - 1 - first) // 2 + 1
        before = 0
        if state.values is not None:
            before = state.values.shape[0] // plane
            values = torch.cat((state.values, values))
            if scales is not None:
                scales = torch.cat((state.scales, scales))
        rows = count * (height // self.stride) * (width // self.stride)
        output = torch.empty((rows, self.outputs), device=values.device, dtype=torch.bfloat16)
        block_m, block_n, block_k, warps, stages = self.config
        with torch.cuda.device(values.device):
            _convolve[(triton.cdiv(rows, block_m) * (self.outputs // block_n),)](
                values, self.weight_scale if scales is None else scales,
                self.weight, self.weight_scale,
                self.weight_scale if self.offset is None else self.offset, self.bias, output,
                rows, self.outputs, first - seen + before - 3, height, width,
                PIXELS=self.pixels, STRIDE=self.stride, C=self.channels,
                BM=block_m, BN=block_n, BK=block_k, GROUP=_GROUP,
                num_warps=warps, num_stages=stages,
            )  # fmt: skip
        state.values = values[-3 * plane :].clone()
        state.scales = None if scales is None else scales[-3 * plane :].clone()
        return output


class Int8LQProj(nn.Module):
    """LQ4xProj.forward_streaming on CUDA, from the frames in 8 bits."""

    def __init__(self, projection):
        super().__init__()
        self.conv1 = Int8CausalConv(projection.conv1, pixels=True)
        self.conv2 = Int8CausalConv(projection.conv2, pixels=False)
        for index, norm in enumerate((projection.norm1, projection.norm2), 1):
            weight = norm.weight.detach().float().flatten().contiguous()
            self.register_buffer(f"norm{index}", weight)
        self.eps = projection.norm1.eps, projection.norm2.eps
        self.out_proj = Int8Linear(projection.out_proj)

    def create_streaming_state(self):
        return _State(), _State()

    def forward_streaming(self, block, state, residual):
        """residual [1, tokens, C] + the projection of an LQBlock."""
        tokens = block.tokens(16)
        height, width = block.shape[3] // 16, block.shape[4] // 16
        hidden = self.conv1(tokens, None, state[0], height, width)
        del tokens
        values, scales, _, _ = quantize(
            hidden, rms_norm=(self.eps[0], self.norm1), silu=True
        )
        del hidden
        hidden = self.conv2(values, scales, state[1], height, width)
        del values, scales
        hidden = quantize(hidden[None], rms_norm=(self.eps[1], self.norm2), silu=True)
        return self.out_proj(hidden, residual=residual)
