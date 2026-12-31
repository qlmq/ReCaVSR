# Added in this fork (2026-12-24). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE). 2027-01-01: fewer channels for enlarged frames.
"""INT8 streaming projection of the LQ frames (``--lq-proj int8``).

The two causal convolutions of LQ4xProj (kernel 4x3x3) as matrix products over tokens
[frame, row, column] of channels: a Triton program gathers its outputs' input tokens for
one kernel position after the other. Tokens have a scale each, and the sums turn to FP32
after every step.

The first convolution's input is 16x16 pixels of the enlarged frames, 768 values. The more
the frames are enlarged, the fewer of them say anything new (108 at 4x): a small product
turns them into the 128 to 512 directions that matter, for which the convolution is made
anew. For hardly enlarged frames, where that would not do, the input is the 8-bit frames
themselves: these INT8 values are exact, and the whole sum stays in INT32.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import nn

from .int8_linear import Int8Linear, quantize
from .pixels import PATCH

# (BM, BN, BK, warps, stages), the fastest on an RTX 4070 Ti Super.
_PIXELS = (256, 128, 128, 8, 3)
_TOKENS = (128, 128, 64, 4, 3)
_GROUP = 8
# How many directions may stand for a token's 768 values, and how much of the convolution's
# output the others may have at most. In pictures it is less than what INT8 weights cost.
_DIRECTIONS = range(128, 513, 64)
_LEFT_OUT = 4e-5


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

    def __init__(self, conv, *, pixels, weight=None):
        """``weight``: used in place of that of ``conv``, for other input channels."""
        super().__init__()
        weight = conv.weight if weight is None else weight
        self.outputs, self.channels, *kernel = weight.shape
        self.pixels, self.stride = pixels, conv.stride[1]
        self.config = _PIXELS if pixels else _TOKENS
        _, block_n, block_k, *_ = self.config
        if (
            kernel != [4, 3, 3] or conv.stride[0] != 2
            or self.channels % block_k or self.outputs % block_n
        ):  # fmt: skip
            raise ValueError("Unexpected convolution for the INT8 LQ projection.")
        weight = weight.flatten(2).transpose(1, 2).flatten(1)  # [N, position, C]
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


def _enlarged_line(scale, correlation):
    """How 16 pixels in a row of a frame that was enlarged ``scale`` times vary together
    [16, 16], for any place of the 16, when a pixel of the small frame and its neighbour have
    ``correlation``."""
    pixels = torch.arange(PATCH, dtype=torch.float64)
    starts = {round(PATCH * token / scale % 1, 6) for token in range(64)}
    total = torch.zeros(PATCH, PATCH, dtype=torch.float64)
    for start in starts:  # of the 16 between two pixels of the small frame
        place = start + (pixels + 0.5) / scale + 0.5
        before = place.floor()
        part = place - before
        apart = before[:, None] - before[None]
        for i, own in ((0, 1 - part), (1, part)):  # bilinear: of two pixels each
            for j, other in ((0, 1 - part), (1, part)):
                total += own[:, None] * other[None] * correlation ** (apart + i - j).abs()
    return total / len(starts)


def _directions(weight, scale):
    """The directions of 16x16 pixels enlarged ``scale`` (height, width) times that matter to
    the first convolution: matrices ``there`` [directions, 768] and ``back`` [768,
    directions], with back @ there @ pixels close to the pixels; None if too many do."""
    # How pixels vary: colors less than brightness and at half the resolution, as in videos;
    # a little of anything else that enlarged frames can hold; and the rounding to 8 bits.
    luma, chroma, any_color = (
        torch.kron(*(_enlarged_line(times * size, near) for size in scale))
        for times, near in ((1, 0.8), (2, 0.9), (1, 0.0))
    )
    axes = torch.tensor([[1, 1, 1], [1, 0, -1], [1, -2, 1]], dtype=torch.float64)
    axes = axes / axes.norm(dim=1, keepdim=True)  # gray, and two of color
    varies = 1e-5 * torch.eye(3 * PATCH**2, dtype=torch.float64)
    for axis, share, plane in zip(axes, (1, 0.06, 0.02), (luma, chroma, chroma)):
        varies += torch.kron(torch.outer(axis, axis), share * plane + 1e-3 * any_color)
    sizes, axes = torch.linalg.eigh(varies)
    sizes = sizes.clamp(min=1e-6).sqrt()
    root = axes * sizes  # root @ root^T = varies
    # The directions of which most of the output comes. (Only the large product is for the
    # GPU: there, FP64 is slow and the first eigh loads a library for 0.3 s.)
    channels = weight.float().transpose(0, 1).flatten(1)
    moved = root.T @ (channels @ channels.T).double().cpu() @ root
    shares, chosen = torch.linalg.eigh(moved)
    # Either sign would do, and which one comes depends on the number of CPU threads: take the
    # one that agrees with a fixed pattern, which looks like nothing in a picture.
    pattern = torch.arange(1, 3 * PATCH**2 + 1, dtype=torch.float64).square().cos()
    chosen = chosen * torch.where(pattern @ root @ chosen < 0, -1.0, 1.0)
    shares, chosen = shares.flip(0), chosen.flip(1)
    left_out = 1 - shares.cumsum(0) / shares.sum()
    count = next((n for n in _DIRECTIONS if left_out[n - 1] < _LEFT_OUT), None)
    if count is None:
        return None
    shares, chosen = shares[:count], chosen[:, :count]
    # INT8 has one scale for the values of a token, and one for the weights of an output. The
    # errors are lowest when each side takes half of a direction's size (in dB), and when no
    # channel stands out: a rotation gives every channel a part of all directions, foremost
    # of the first one, the brightness.
    place = torch.arange(count, dtype=torch.float64)
    turn = torch.cos(torch.pi / count * (place[:, None] + 0.5) * place) * (2 / count) ** 0.5
    turn[:, 0] *= 0.5**0.5
    size = shares**0.25
    there, back = turn * size @ chosen.T @ (axes / sizes).T, root @ chosen @ (turn / size).T
    return there.to(weight.device), back.to(weight.device)


class Int8LQProj(nn.Module):
    """LQ4xProj.forward_streaming on CUDA, from the frames in 8 bits. ``scale``: how many
    times (height, width) the frames were enlarged, if that is known."""

    def __init__(self, projection, scale=None):
        super().__init__()
        directions = weight = shift = None
        if scale is not None:
            directions = _directions(projection.conv1.weight, scale)
        if directions is not None:
            there, back = directions
            weight = torch.einsum("ncthw,cd->ndthw", projection.conv1.weight.double(), back)
            weight = weight.to(torch.bfloat16)
            # A value s of LQBlock.tokens is (s + 0.5) / 127.5.
            directions = (there.T / 127.5).half().contiguous()
            shift = (there.sum(1) * (0.5 / 127.5)).half()
        self.register_buffer("directions", directions)
        self.register_buffer("shift", shift)
        self.conv1 = Int8CausalConv(projection.conv1, pixels=directions is None, weight=weight)
        self.conv2 = Int8CausalConv(projection.conv2, pixels=False)
        for index, norm in enumerate((projection.norm1, projection.norm2), 1):
            weight = norm.weight.detach().float().flatten().contiguous()
            self.register_buffer(f"norm{index}", weight)
        self.eps = projection.norm1.eps, projection.norm2.eps
        self.out_proj = Int8Linear(projection.out_proj)

    def create_streaming_state(self):
        return _State(), _State()

    def turn(self, tokens):
        """Tokens of pixels to ``directions``."""
        return torch.addmm(self.shift, tokens.half(), self.directions)

    def forward_streaming(self, block, state, residual):
        """residual [1, tokens, C] + the projection of an LQBlock."""
        height, width = (size // PATCH for size in block.shape[3:])
        if self.directions is None:
            values, scales = block.tokens(), None
        else:
            values, scales, _, _ = quantize(block.tokens(self.turn))
        hidden = self.conv1(values, scales, state[0], height, width)
        del values
        values, scales, _, _ = quantize(
            hidden, rms_norm=(self.eps[0], self.norm1), silu=True
        )
        del hidden
        hidden = self.conv2(values, scales, state[1], height, width)
        del values, scales
        hidden = quantize(hidden[None], rms_norm=(self.eps[1], self.norm2), silu=True)
        return self.out_proj(hidden, residual=residual)
