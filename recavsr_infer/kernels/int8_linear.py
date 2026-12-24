# Added in this fork (2026-12-21). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE). Adapted from the RelayVSR fork's
# refvsr_inference/models/wan/_int8_linear.py (Apache License 2.0). 2026-12-24: RMSNorm and
# SiLU before the quantization, a gated residual, SiLU and SwiGLU inside the product, and
# scales per group of columns (Chunked), also from RelayVSR.
"""INT8 linear layers (``--dit-linear int8``, ``--decoder-precision int8``).

Weights are quantized once per output channel and activations per token (row), both
symmetric to [-127, 127]; the matrix product accumulates in INT32, which GeForce Ada GPUs
run at twice the rate of BF16 with an FP32 accumulator. One Triton kernel quantizes the
activations (optionally after a normalization), another multiplies and applies the two
scales, the bias and what follows the layer (an activation, or a residual to add) before
writing BF16, so no INT32 product reaches memory.

Where a kernel sees only some columns of a token (an attention head, or the hidden columns
of SwiGLU in the product's own program), it quantizes them with a scale of their own
(Chunked). The next product then converts its INT32 sum to FP32 after every such group.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl

# (BM, BN, BK, warps, stages) of the product, the fastest on an RTX 4070 Ti Super.
_LARGE = (256, 128, 128, 8, 3)
_SMALL = (128, 128, 64, 4, 4)  # K up to 512
_SWIGLU = (128, 256, 64, 8, 3)  # 256 gate and up columns -> 128 hidden ones
_CHUNKED = {128: (128, 64, 128, 4, 3), 64: (128, 128, 64, 4, 3)}  # by columns per scale
_GROUP = 8


def _config(depth):
    return _SMALL if depth <= 512 else _LARGE


@triton.jit(do_not_specialize=["M", "stride"])
def _quantize(
    X, Q, S, FACTOR, ADD, M, K, stride, eps,
    LAYER_NORM: tl.constexpr, RMS_NORM: tl.constexpr, SILU: tl.constexpr,
    ROWS: tl.constexpr, BK: tl.constexpr,
):  # fmt: skip
    """Q[m] = round(x[m] / s[m]), s[m] = max|x[m]| / 127, ROWS rows at a time.
    LAYER_NORM: x = LayerNorm(X) * FACTOR + ADD. RMS_NORM: x = RMSNorm(X) * FACTOR.
    SILU: then x = silu(x)."""
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    columns = tl.arange(0, BK)
    row_valid = rows < M
    mask = row_valid[:, None] & (columns < K)[None, :]
    offsets = rows.to(tl.int64)[:, None] * stride + columns[None, :]
    x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
    if LAYER_NORM:
        x = tl.where(mask, x - (tl.sum(x, axis=1) / K)[:, None], 0.0)
    if LAYER_NORM or RMS_NORM:
        inverse = tl.rsqrt(tl.sum(x * x, axis=1) / K + eps)
        factor = tl.load(FACTOR + columns, mask=columns < K, other=0.0)
        x = x * inverse[:, None] * factor[None, :]
    if LAYER_NORM:
        x += tl.load(ADD + columns, mask=columns < K, other=0.0)[None, :]
    if SILU:
        x = x * tl.sigmoid(x)
    scale = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12) / 127.0
    y = x * (1.0 / scale)[:, None]
    y = tl.where(y >= 0, tl.floor(y + 0.5), tl.ceil(y - 0.5))  # half away from zero
    output = Q + rows.to(tl.int64)[:, None] * K + columns[None, :]
    tl.store(output, y.to(tl.int8), mask=mask)
    tl.store(S + rows, scale, mask=row_valid)


@triton.jit(do_not_specialize=["M", "scale_row_stride", "scale_chunk_stride"])
def _matmul(
    A, B, C, A_SCALE, B_SCALE, C_SCALE, BIAS, RESIDUAL, GATE, M, N, K,
    a_row_stride, a_chunk_stride, scale_row_stride, scale_chunk_stride,
    HAS_BIAS: tl.constexpr, GELU: tl.constexpr, SILU: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr, GATED: tl.constexpr,
    CHUNKED: tl.constexpr, SWIGLU: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
):  # fmt: skip
    """C[M, N] = (A[M, K] @ B[N, K]^T) * a_scale[:, None] * b_scale + bias, then GELU or
    SiLU, * GATE[N], + RESIDUAL[M, N].
    CHUNKED: A has a scale per row and BK columns.
    SWIGLU: B's rows alternate between gate and up; C is INT8 [M, N / 2] with a scale
    per row and BN / 2 columns."""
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
    safe_rows = tl.where(row_valid, rows, 0).to(tl.int64)
    a_pointer = A + safe_rows[:, None] * a_row_stride + depth[None, :]
    # B's rows are read along K (contiguous) and transposed: 15% faster than reading
    # [BK, BN] tiles directly.
    b_pointer = B + columns.to(tl.int64)[:, None] * K + depth[None, :]
    b_scale = tl.load(B_SCALE + columns)
    if CHUNKED:
        y = tl.zeros([BM, BN], dtype=tl.float32)
        scale_pointer = A_SCALE + safe_rows * scale_row_stride
        for _ in range(0, K, BK):
            part = tl.dot(tl.load(a_pointer), tl.trans(tl.load(b_pointer)), out_dtype=tl.int32)
            y += part.to(tl.float32) * tl.load(scale_pointer)[:, None]
            a_pointer += a_chunk_stride
            b_pointer += BK
            scale_pointer += scale_chunk_stride
        y = y * b_scale[None, :]
    else:
        accumulator = tl.zeros([BM, BN], dtype=tl.int32)
        for _ in range(0, K, BK):
            accumulator = tl.dot(
                tl.load(a_pointer), tl.trans(tl.load(b_pointer)), accumulator, out_dtype=tl.int32
            )
            a_pointer += BK
            b_pointer += BK
        a_scale = tl.load(A_SCALE + rows, mask=row_valid, other=0.0)
        y = accumulator.to(tl.float32) * a_scale[:, None] * b_scale[None, :]
    if HAS_BIAS:
        y += tl.load(BIAS + columns).to(tl.float32)[None, :]
    if GELU:  # tanh approximation, as diffusers' GELU(approximate="tanh")
        inner = 0.7978845608028654 * (y + 0.044715 * y * y * y)
        y = 0.5 * y * (1.0 + tl.extra.cuda.libdevice.tanh(inner))
    if SILU:
        y = y * tl.sigmoid(y)
    if SWIGLU:
        HIDDEN: tl.constexpr = BN // 2
        gate, up = tl.split(tl.reshape(y, (BM, HIDDEN, 2)))
        y = gate * tl.sigmoid(gate) * up
        scale = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-12) / 127.0
        y = y * (1.0 / scale)[:, None]
        y = tl.where(y >= 0, y + 0.5, y - 0.5)  # half away from zero
        offsets = rows.to(tl.int64)[:, None] * (N // 2) + tile_n * HIDDEN
        offsets = offsets + tl.arange(0, HIDDEN)[None, :]
        tl.store(C + offsets, y.to(tl.int8), mask=row_valid[:, None])
        tl.store(C_SCALE + rows * tiles_n + tile_n, scale, mask=row_valid)
    else:
        offsets = rows.to(tl.int64)[:, None] * N + columns[None, :]
        if GATED:
            y = y * tl.load(GATE + columns)[None, :]
        if HAS_RESIDUAL:
            y += tl.load(RESIDUAL + offsets, mask=row_valid[:, None], other=0.0).to(tl.float32)
        tl.store(C + offsets, y.to(C.dtype.element_ty), mask=row_valid[:, None])


class Quantized(NamedTuple):
    """An already quantized input that Int8Linear takes in place of a tensor."""

    values: torch.Tensor  # INT8 [rows, K]
    scales: torch.Tensor  # FP32 [rows]
    shape: torch.Size  # of the tensor it stands for
    dtype: torch.dtype


class Chunked(NamedTuple):
    """The same with one FP32 scale per row and ``columns`` columns. The strides are in
    elements, from one row to the next and from one group of columns to the next."""

    values: torch.Tensor
    scales: torch.Tensor
    shape: torch.Size
    dtype: torch.dtype
    columns: int
    row_stride: int
    chunk_stride: int
    scale_row_stride: int
    scale_chunk_stride: int

    @classmethod
    def heads(cls, values, scales, dtype=torch.bfloat16):
        """An attention's output, INT8 [H, T, D] with scales [H, T], as [1, T, H * D]."""
        heads, tokens, dim = values.shape
        shape = torch.Size((1, tokens, heads * dim))
        return cls(values, scales, shape, dtype, dim, dim, tokens * dim, 1, tokens)


def dequantize(hidden):
    """The tensor that a Chunked stands for."""
    rows, columns = hidden.shape[:-1].numel(), hidden.columns
    chunks = hidden.shape[-1] // columns
    values = hidden.values.as_strided(
        (rows, chunks, columns), (hidden.row_stride, hidden.chunk_stride, 1)
    )
    scales = hidden.scales.as_strided(
        (rows, chunks, 1), (hidden.scale_row_stride, hidden.scale_chunk_stride, 1)
    )
    return (values * scales).to(hidden.dtype).reshape(hidden.shape)


def quantize(tensor, layer_norm=None, rms_norm=None, silu=False):
    """Quantize a CUDA tensor [..., K]; with ``layer_norm`` = (eps, factor, add),
    LayerNorm(tensor) * factor + add for contiguous FP32 factor and add [K]; with
    ``rms_norm`` = (eps, factor), RMSNorm(tensor) * factor; ``silu`` after either."""
    rows = tensor.reshape(-1, tensor.shape[-1])
    if rows.stride(-1) != 1:
        rows = rows.contiguous()
    count, depth = rows.shape
    values = torch.empty((count, depth), device=rows.device, dtype=torch.int8)
    scales = torch.empty((count,), device=rows.device, dtype=torch.float32)
    if count:
        width = triton.next_power_of_2(depth)
        per_program = max(1, 8192 // width)
        eps, factor, add = 0.0, scales, scales
        if layer_norm is not None:
            eps, factor, add = layer_norm
        elif rms_norm is not None:
            eps, factor = rms_norm
        with torch.cuda.device(rows.device):
            _quantize[(triton.cdiv(count, per_program),)](
                rows, values, scales, factor, add, count, depth, rows.stride(0), eps,
                LAYER_NORM=layer_norm is not None, RMS_NORM=rms_norm is not None, SILU=silu,
                ROWS=per_program, BK=width, num_warps=8 if per_program * width >= 8192 else 4,
            )  # fmt: skip
    return Quantized(values, scales, tensor.shape, tensor.dtype)


def _multiply(
    hidden, weight, weight_scale, bias, output, output_scale=None, *,
    gelu=False, silu=False, residual=None, gate=None, swiglu=False,
):  # fmt: skip
    """Launch _matmul on a Quantized or Chunked input."""
    rows = hidden.shape[:-1].numel()
    outputs, depth = weight.shape
    chunked = isinstance(hidden, Chunked)
    if chunked:
        block_m, block_n, block_k, warps, stages = _CHUNKED[hidden.columns]
        strides = hidden[5:]
        if depth % block_k:
            raise ValueError("The input's groups of columns do not fit this layer.")
    else:
        block_m, block_n, block_k, warps, stages = _SWIGLU if swiglu else _config(depth)
        strides = (depth, 0, 0, 0)
    if not rows:
        return
    unused = weight_scale
    with torch.cuda.device(weight.device):
        _matmul[(triton.cdiv(rows, block_m) * (outputs // block_n),)](
            hidden.values, weight, output, hidden.scales, weight_scale,
            unused if output_scale is None else output_scale,
            unused if bias is None else bias,
            output if residual is None else residual,
            unused if gate is None else gate,
            rows, outputs, depth, *strides,
            HAS_BIAS=bias is not None, GELU=gelu, SILU=silu,
            HAS_RESIDUAL=residual is not None, GATED=gate is not None,
            CHUNKED=chunked, SWIGLU=swiglu,
            BM=block_m, BN=block_n, BK=block_k, GROUP=_GROUP,
            num_warps=warps, num_stages=stages,
        )  # fmt: skip


class Int8Linear(torch.nn.Module):
    """nn.Linear ``layers`` that share an input, computed side by side as one CUDA
    layer with INT8 weights (FP32 scale per output) and INT8 activations; ``gelu``
    applies GELU (tanh) to the output, ``silu`` SiLU."""

    def __init__(self, *layers, gelu=False, silu=False):
        super().__init__()
        weight = torch.cat([layer.weight for layer in layers])
        self.out_features, self.in_features = weight.shape
        if not weight.is_cuda:
            raise ValueError("INT8 linear layers need a CUDA device.")
        _, block_n, block_k, *_ = _config(self.in_features)
        if self.in_features % block_k or self.out_features % block_n:
            raise ValueError(f"Unsupported INT8 linear shape {tuple(weight.shape)}.")
        values, scales, _, _ = quantize(weight)
        bias = None
        if layers[0].bias is not None:
            bias = torch.cat([layer.bias for layer in layers])
        self.register_buffer("weight", values)
        self.register_buffer("weight_scale", scales)
        self.register_buffer("bias", bias)
        self.gelu, self.silu = gelu, silu

    def forward(self, hidden, residual=None, gate=None):
        """[..., N] from a tensor, Quantized or Chunked [..., K]; with ``residual``
        (contiguous [..., N]), residual + output * gate (contiguous FP32 [N], or 1)."""
        if not isinstance(hidden, (Quantized, Chunked)):
            hidden = quantize(hidden)
        shape = (*hidden.shape[:-1], self.out_features)
        output = torch.empty(shape, device=self.weight.device, dtype=hidden.dtype)
        if residual is not None and (
            residual.numel() != output.numel() or not residual.is_contiguous()
        ):
            raise ValueError("The residual must be contiguous and match the output.")
        _multiply(
            hidden, self.weight, self.weight_scale, self.bias, output,
            gelu=self.gelu, silu=self.silu, residual=residual, gate=gate,
        )  # fmt: skip
        return output


class Int8SwiGLU(torch.nn.Module):
    """SwiGLU's ``gate`` and ``up`` nn.Linear in INT8, with silu(gate) * up quantized for
    the next layer in the same kernel."""

    def __init__(self, gate, up):
        super().__init__()
        self.hidden_features, self.in_features = gate.weight.shape
        _, block_n, block_k, *_ = _SWIGLU
        self.columns = block_n // 2
        if self.hidden_features % self.columns or self.in_features % block_k:
            raise ValueError(f"Unsupported SwiGLU projection {tuple(gate.weight.shape)}.")
        weight = torch.stack((gate.weight, up.weight), dim=1).flatten(0, 1)
        values, scales, _, _ = quantize(weight)
        self.register_buffer("weight", values)
        self.register_buffer("weight_scale", scales)
        self.register_buffer("bias", torch.stack((gate.bias, up.bias), dim=1).flatten())

    def forward(self, hidden):
        """The hidden layer as Chunked, from a Quantized input."""
        rows, device = hidden.shape[:-1].numel(), self.weight.device
        chunks = self.hidden_features // self.columns
        output = torch.empty((rows, self.hidden_features), device=device, dtype=torch.int8)
        scales = torch.empty((rows, chunks), device=device, dtype=torch.float32)
        _multiply(
            hidden, self.weight, self.weight_scale, self.bias, output, scales, swiglu=True
        )
        shape = torch.Size((*hidden.shape[:-1], self.hidden_features))
        return Chunked(
            output, scales, shape, hidden.dtype,
            self.columns, self.hidden_features, self.columns, chunks, 1,
        )  # fmt: skip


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
