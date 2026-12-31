# Added in this fork (2026-12-21). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE). Adapted from the RelayVSR fork's
# refvsr_inference/models/wan/_rope_triton.py and _modulation_triton.py (Apache
# License 2.0). 2027-01-01: modulation in BF16, too.
"""One-pass versions of the models' elementwise arithmetic for eager inference.

The eager code computes in FP32 and writes every step to memory: a rotary embedding
takes eight kernels, ``(normed * (1 + scale) + shift)`` and ``(hidden + output * gate)``
three to five. These do the same arithmetic in one kernel each. FP fusion is off, since
a multiply-add would skip the rounding of a product, so the values are bit-identical.
torch.compile fuses the plain code by itself and keeps using it.
"""

import torch
import triton
import triton.language as tl

_TOKENS = 16  # per program of _rotate
_ROWS, _COLUMNS = 8, 512  # per program of _scale_add


@triton.jit
def _rotate(
    X, COS, SIN, OUT, T, H, x_batch_stride, x_token_stride, x_head_stride, table_stride,
    token_stride, head_stride,
    HALF: tl.constexpr, BT: tl.constexpr,
):  # fmt: skip
    batch = tl.program_id(1).to(tl.int64)
    tokens = (tl.program_id(0) * BT + tl.arange(0, BT)).to(tl.int64)[:, None]
    pairs = 2 * tl.arange(0, HALF)[None, :]
    valid = tokens < T
    # The tables hold every value twice. All heads share them.
    cosine = tl.load(COS + tokens * table_stride + pairs, valid, 0.0)
    sine = tl.load(SIN + tokens * table_stride + pairs, valid, 0.0)
    source = X + batch * x_batch_stride + tokens * x_token_stride + pairs
    target = OUT + batch * T * H * (2 * HALF) + tokens * token_stride + pairs
    dtype = OUT.dtype.element_ty
    for _ in range(0, H):
        first = tl.load(source, valid, 0.0).to(tl.float32)
        second = tl.load(source + 1, valid, 0.0).to(tl.float32)
        tl.store(target, (first * cosine - second * sine).to(dtype), valid)
        tl.store(target + 1, (first * sine + second * cosine).to(dtype), valid)
        source += x_head_stride
        target += head_stride


def can_rotate(tensor, cosines, sines):
    """Whether rotate() applies: eager CUDA inference on BF16/FP16 [B,T,H,D] with
    FP32 tables [1,T,1,D]."""
    half = tensor.shape[-1] // 2
    return (
        not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and tensor.is_cuda
        and tensor.dtype in (torch.bfloat16, torch.float16)
        and tensor.stride(-1) == 1
        and tensor.shape[-1] == 2 * half
        and triton.next_power_of_2(half) == half
        and cosines.shape == sines.shape == (1, tensor.shape[1], 1, tensor.shape[3])
        and cosines.dtype == sines.dtype == torch.float32
        and cosines.is_contiguous()
        and sines.is_contiguous()
    )


def rotate(tensor, cosines, sines):
    """tensor [B,T,H,D] (any strides, D contiguous) rotated, contiguous."""
    batch, tokens, heads, dim = tensor.shape
    output = torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
    with torch.cuda.device(tensor.device):
        _rotate[(triton.cdiv(tokens, _TOKENS), batch)](
            tensor, cosines, sines, output, tokens, heads,
            tensor.stride(0), tensor.stride(1), tensor.stride(2), dim, heads * dim, dim,
            dim // 2, _TOKENS, num_warps=4, enable_fp_fusion=False,
        )  # fmt: skip
    return output


def rotate_heads(tensor, cosines, sines, dtype):
    """tensor [B,H,T,D] (any strides, D contiguous), rotated in FP32 with tables [T,D],
    contiguous in ``dtype``; None if the kernel does not apply."""
    batch, heads, tokens, dim = tensor.shape
    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or not tensor.is_cuda
        or tensor.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or tensor.stride(-1) != 1
        or dim % 2
        or triton.next_power_of_2(dim // 2) != dim // 2
        or not cosines.shape == sines.shape == (tokens, dim)
        or not cosines.dtype == sines.dtype == torch.float32
        or not (cosines.is_contiguous() and sines.is_contiguous())
    ):
        return None
    output = torch.empty(tensor.shape, dtype=dtype, device=tensor.device)
    with torch.cuda.device(tensor.device):
        _rotate[(triton.cdiv(tokens, _TOKENS), batch)](
            tensor, cosines, sines, output, tokens, heads,
            tensor.stride(0), tensor.stride(2), tensor.stride(1), dim, dim, tokens * dim,
            dim // 2, _TOKENS, num_warps=4, enable_fp_fusion=False,
        )  # fmt: skip
    return output


@triton.jit
def _scale_add(
    X, FACTOR, ADD, OUT, T, D, GATED: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr
):
    """GATED: ADD[t, d] + X[t, d] * FACTOR[d]; else X[t, d] * FACTOR[d] + ADD[d]."""
    batch = tl.program_id(2).to(tl.int64)
    tokens = (tl.program_id(0) * BT + tl.arange(0, BT))[:, None]
    columns = (tl.program_id(1) * BD + tl.arange(0, BD))[None, :]
    valid_columns = columns < D
    valid = (tokens < T) & valid_columns
    offsets = (batch * T + tokens) * D + columns
    shared = batch * D + columns
    x = tl.load(X + offsets, valid, 0.0).to(tl.float32)
    factor = tl.load(FACTOR + shared, valid_columns, 0.0)
    if GATED:
        add = tl.load(ADD + offsets, valid, 0.0).to(tl.float32)
    else:
        add = tl.load(ADD + shared, valid_columns, 0.0)
    tl.store(OUT + offsets, (x * factor + add).to(OUT.dtype.element_ty), valid)


def _run(x, factor, add, dtype, gated):
    batch, tokens, dim = x.shape
    output = torch.empty(x.shape, dtype=dtype, device=x.device)
    grid = (triton.cdiv(tokens, _ROWS), triton.cdiv(dim, _COLUMNS), batch)
    with torch.cuda.device(x.device):
        _scale_add[grid](
            x, factor, add, output, tokens, dim, gated, _ROWS, _COLUMNS,
            num_warps=4, enable_fp_fusion=False,
        )  # fmt: skip
    return output


def _shared(x, *modulation):
    """Eager CUDA inference on contiguous [B,T,D] with [B,1,D] modulation."""
    return (
        not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and x.is_cuda
        and x.ndim == 3
        and x.is_contiguous()
        and all(
            m.shape == (x.shape[0], 1, x.shape[2]) and m.is_floating_point()
            for m in modulation
        )
    )


def modulate(normed, scale, shift, dtype):
    """(normed * (1 + scale) + shift).to(dtype), normed in FP32."""
    if normed.dtype == torch.float32 and _shared(normed, scale, shift):
        factor, add = ((1 + scale).float(), shift.float())  # exact, as the operators do it
        return _run(normed, factor.contiguous(), add.contiguous(), dtype, False)
    return (normed * (1 + scale) + shift).to(dtype)


def add_gated(hidden, output, gate):
    """(hidden.float() + output.float() * gate) in hidden's dtype."""
    if (
        output.shape == hidden.shape
        and output.is_contiguous()
        and _shared(hidden, gate)
    ):
        return _run(output, gate.float().contiguous(), hidden, hidden.dtype, True)
    return (hidden.float() + output.float() * gate).to(hidden.dtype)
