# Added in this fork (2026-12-21). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE). Adapted from the RelayVSR fork's
# refvsr_inference/models/wan/_int8_linear.py (Apache License 2.0).
"""INT8 linear layers for the DiT blocks (``--dit-linear int8``).

Weights are quantized once per output channel and activations per token (row), both
symmetric to [-127, 127]; the matrix product accumulates in INT32, which GeForce Ada GPUs
run at twice the rate of BF16 with an FP32 accumulator. One Triton kernel quantizes the
activations (optionally after a modulated LayerNorm), another multiplies and applies the
two scales and the bias (and GELU) before writing BF16, so no INT32 product reaches memory.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

# Tile of the product: the fastest on an RTX 4070 Ti Super for these layers.
_BM, _BN, _BK, _WARPS, _STAGES = 256, 128, 128, 8, 3
_GROUP = 8


@triton.jit
def _quantize(
    X, Q, S, FACTOR, ADD, M, K, stride, eps,
    LAYER_NORM: tl.constexpr, ROWS: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
    """Q[m] = round(x[m] / s[m]), s[m] = max|x[m]| / 127, ROWS rows at a time.
    LAYER_NORM: x = LayerNorm(X) * FACTOR + ADD."""
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    columns = tl.arange(0, BK)
    row_valid = rows < M
    mask = row_valid[:, None] & (columns < K)[None, :]
    offsets = rows.to(tl.int64)[:, None] * stride + columns[None, :]
    x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
    if LAYER_NORM:
        x = tl.where(mask, x - (tl.sum(x, axis=1) / K)[:, None], 0.0)
        inverse = tl.rsqrt(tl.sum(x * x, axis=1) / K + eps)
        factor = tl.load(FACTOR + columns, mask=columns < K, other=0.0)
        add = tl.load(ADD + columns, mask=columns < K, other=0.0)
        x = x * inverse[:, None] * factor[None, :] + add[None, :]
    scale = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12) / 127.0
    y = x * (1.0 / scale)[:, None]
    y = tl.where(y >= 0, tl.floor(y + 0.5), tl.ceil(y - 0.5))  # half away from zero
    output = Q + rows.to(tl.int64)[:, None] * K + columns[None, :]
    tl.store(output, y.to(tl.int8), mask=mask)
    tl.store(S + rows, scale, mask=row_valid)


@triton.jit
def _matmul(
    A, B, C, A_SCALE, B_SCALE, BIAS, M, N, K,
    HAS_BIAS: tl.constexpr, GELU: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
):  # fmt: skip
    """C[M, N] = (A[M, K] @ B[N, K]^T) * a_scale[:, None] * b_scale + bias, then GELU."""
    pid = tl.program_id(0)
    tiles_m = tl.cdiv(M, BM)
    tiles_n = tl.cdiv(N, BN)
    per_group = GROUP * tiles_n
    first_m = (pid // per_group) * GROUP
    group_m = min(tiles_m - first_m, GROUP)
    tile_m = first_m + (pid % per_group) % group_m
    tile_n = (pid % per_group) // group_m
    rows = tile_m * BM + tl.arange(0, BM)
    columns = tile_n * BN + tl.arange(0, BN)
    depth = tl.arange(0, BK)
    row_valid = rows < M
    a_pointer = A + tl.where(row_valid, rows, 0).to(tl.int64)[:, None] * K + depth[None, :]
    # B's rows are read along K (contiguous) and transposed: 15% faster than reading
    # [BK, BN] tiles directly.
    b_pointer = B + columns.to(tl.int64)[:, None] * K + depth[None, :]
    accumulator = tl.zeros([BM, BN], dtype=tl.int32)
    for _ in range(0, K, BK):
        accumulator = tl.dot(
            tl.load(a_pointer), tl.trans(tl.load(b_pointer)), accumulator, out_dtype=tl.int32
        )
        a_pointer += BK
        b_pointer += BK
    a_scale = tl.load(A_SCALE + rows, mask=row_valid, other=0.0)
    b_scale = tl.load(B_SCALE + columns)
    y = accumulator.to(tl.float32) * a_scale[:, None] * b_scale[None, :]
    if HAS_BIAS:
        y += tl.load(BIAS + columns).to(tl.float32)[None, :]
    if GELU:  # tanh approximation, as diffusers' GELU(approximate="tanh")
        inner = 0.7978845608028654 * (y + 0.044715 * y * y * y)
        y = 0.5 * y * (1.0 + tl.extra.cuda.libdevice.tanh(inner))
    offsets = rows.to(tl.int64)[:, None] * N + columns[None, :]
    tl.store(C + offsets, y.to(C.dtype.element_ty), mask=row_valid[:, None])


class Quantized(NamedTuple):
    """An already quantized input that Int8Linear takes in place of a tensor."""

    values: torch.Tensor  # INT8 [rows, K]
    scales: torch.Tensor  # FP32 [rows]
    shape: torch.Size  # of the tensor it stands for
    dtype: torch.dtype


def quantize(tensor, layer_norm=None):
    """Quantize a CUDA tensor [..., K]; with ``layer_norm`` = (eps, factor, add),
    LayerNorm(tensor) * factor + add for contiguous FP32 factor and add [K]."""
    rows = tensor.reshape(-1, tensor.shape[-1])
    if rows.stride(-1) != 1:
        rows = rows.contiguous()
    count, depth = rows.shape
    values = torch.empty((count, depth), device=rows.device, dtype=torch.int8)
    scales = torch.empty((count,), device=rows.device, dtype=torch.float32)
    if count:
        width = triton.next_power_of_2(depth)
        per_program = max(1, 8192 // width)
        eps, factor, add = (0.0, scales, scales) if layer_norm is None else layer_norm
        with torch.cuda.device(rows.device):
            _quantize[(triton.cdiv(count, per_program),)](
                rows, values, scales, factor, add, count, depth, rows.stride(0), eps,
                LAYER_NORM=layer_norm is not None, ROWS=per_program, BK=width,
                num_warps=8 if per_program * width >= 8192 else 4,
            )  # fmt: skip
    return Quantized(values, scales, tensor.shape, tensor.dtype)


class Int8Linear(torch.nn.Module):
    """nn.Linear ``layers`` that share an input, computed side by side as one CUDA
    layer with INT8 weights (FP32 scale per output) and INT8 activations; ``gelu``
    applies GELU (tanh) to the output."""

    def __init__(self, *layers, gelu=False):
        super().__init__()
        weight = torch.cat([layer.weight for layer in layers])
        self.out_features, self.in_features = weight.shape
        if not weight.is_cuda:
            raise ValueError("INT8 linear layers need a CUDA device.")
        if self.in_features % _BK or self.out_features % _BN:
            raise ValueError(f"Unsupported INT8 linear shape {tuple(weight.shape)}.")
        values, scales, _, _ = quantize(weight)
        bias = None
        if layers[0].bias is not None:
            bias = torch.cat([layer.bias for layer in layers])
        self.register_buffer("weight", values)
        self.register_buffer("weight_scale", scales)
        self.register_buffer("bias", bias)
        self.gelu = gelu

    def forward(self, hidden):
        """[..., N] from a tensor or a Quantized [..., K]."""
        if not isinstance(hidden, Quantized):
            hidden = quantize(hidden)
        rows = hidden.values.shape[0]
        output = torch.empty(
            (*hidden.shape[:-1], self.out_features),
            device=hidden.values.device,
            dtype=hidden.dtype,
        )
        if rows:
            with torch.cuda.device(output.device):
                _matmul[(triton.cdiv(rows, _BM) * (self.out_features // _BN),)](
                    hidden.values, self.weight, output, hidden.scales, self.weight_scale,
                    self.weight_scale if self.bias is None else self.bias,
                    rows, self.out_features, self.in_features,
                    HAS_BIAS=self.bias is not None, GELU=self.gelu,
                    BM=_BM, BN=_BN, BK=_BK, GROUP=_GROUP,
                    num_warps=_WARPS, num_stages=_STAGES,
                )  # fmt: skip
        return output


# The checkpoint's names, within a block, of the weights quantize_block stores in INT8.
QUANTIZED_WEIGHTS = frozenset(
    f"{name}.weight"
    for name in (
        "attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0",
        "attn2.to_q", "attn2.to_out.0", "ffn.net.0.proj", "ffn.net.2",
    )
)  # fmt: skip


@torch.no_grad()
def quantize_block(block):
    """Replace a CUDA transformer block's linear layers, except cross-attention's K and
    V, which run once per video on the prompt."""
    own, cross, feed_forward = block.attn1, block.attn2, block.ffn.net
    if own.fused_projections or feed_forward[0].approximate != "tanh":
        raise ValueError("Unexpected transformer block layout for INT8 linear layers.")
    own.to_qkv = Int8Linear(own.to_q, own.to_k, own.to_v)
    own.fused_projections = True
    del own.to_q, own.to_k, own.to_v
    own.to_out[0] = Int8Linear(own.to_out[0])
    cross.to_q = Int8Linear(cross.to_q)
    cross.to_out[0] = Int8Linear(cross.to_out[0])
    feed_forward[0] = Int8Linear(feed_forward[0].proj, gelu=True)
    feed_forward[2] = Int8Linear(feed_forward[2])
