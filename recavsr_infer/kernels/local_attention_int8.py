# Added in this fork (2026-12-21). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE). 2026-12-24: one key window per query tile, keys
# cached in INT8, INT8 output, and the cross-attention.
"""INT8 variant of the DiT's attention (``--dit-attention int8``). Not bit-identical.

INT8 queries and keys (one scale per token and head, so the dot products are exact
integers), and FP16 probabilities and values. GeForce Ada tensor cores run these at twice
the rate of BF16 with an FP32 accumulator.

The window that ``local_attention`` centres on every query is centred on a tile of 4x8
queries here, so that a program computes no scores only to mask them. The KV slots are the
same. A frame's keys are one INT8 plane, [heads, tokens, dim] and then the FP32 scales
[heads, tokens].
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .int8_linear import Chunked

# Query tile (height, width; two latent frames), keys per step, warps. On an RTX 4070 Ti
# Super 4x16 tiles are 10% faster, but change the output more.
_BH, _BW, _BT, _BN, _WARPS = 4, 8, 2, 64, 4
_ROWS = 64  # tokens per program of _cross


@triton.jit
def _store_output(result, OUT, SCALE, row, valid, DIM: tl.constexpr):
    """[tokens, DIM] in INT8 at OUT[row], with a scale per token."""
    scale = tl.maximum(tl.max(tl.abs(result), 1), 1e-12) / 127.0
    result = result * (1.0 / scale)[:, None]
    result = tl.where(result >= 0, result + 0.5, result - 0.5)  # half away from zero
    target = OUT + row[:, None] * DIM + tl.arange(0, DIM)[None, :]
    tl.store(target, result.to(tl.int8), valid[:, None])
    tl.store(SCALE + row, scale, valid)


@triton.jit(do_not_specialize=["HEIGHT", "WIDTH"])
def _attend(
    Q, Q_SCALE, CK, CK_SCALE, CV, PK, PK_SCALE, PV, SLOTS, OUT, OUT_SCALE,
    HEIGHT, WIDTH, k_frame_stride, scale_frame_stride, v_frame_stride,
    QT: tl.constexpr, CAP: tl.constexpr, DIM: tl.constexpr,
    WH: tl.constexpr, WW: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
    BT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    head = tl.program_id(2).to(tl.int64)
    span = HEIGHT * WIDTH
    tiles_x = tl.cdiv(WIDTH, BW)
    tile_y = tl.program_id(0) * BH
    tile_x = tl.program_id(1) % tiles_x * BW
    index = tl.arange(0, BM)
    qt = tl.program_id(1) // tiles_x * BT + index // (BH * BW)
    qy, qx = tile_y + index // BW % BH, tile_x + index % BW
    valid_q = (qt < QT) & (qy < HEIGHT) & (qx < WIDTH)
    q_row = tl.where(valid_q, (head * QT + qt) * span + qy * WIDTH + qx, 0)
    d = tl.arange(0, DIM)
    q = tl.load(Q + q_row[:, None] * DIM + d[None, :], valid_q[:, None], 0)
    softmax_scale: tl.constexpr = DIM**-0.5 * 1.4426950408889634  # for exp2
    q_scale = tl.load(Q_SCALE + q_row, valid_q, 0.0) * softmax_scale
    top = tl.minimum(tl.maximum(tile_y + BH // 2 - WH // 2, 0), HEIGHT - WH)
    left = tl.minimum(tl.maximum(tile_x + BW // 2 - WW // 2, 0), WIDTH - WW)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.full((BM,), 0, tl.float32)
    acc = tl.full((BM, DIM), 0, tl.float32)
    for plane in range(CAP + QT):
        if plane < CAP:
            slot = tl.load(SLOTS + plane)
            keys, scales, values = PK, PK_SCALE, PV
        else:
            slot = plane - CAP
            keys, scales, values = CK, CK_SCALE, CV
        if slot >= 0:  # -1: an unused slot
            place = slot.to(tl.int64)
            keys += place * k_frame_stride + head * span * DIM
            scales += place * scale_frame_stride + head * span
            values += place * v_frame_stride + head * span * DIM
            for chunk in range(tl.cdiv(WH * WW, BN)):
                p = chunk * BN + tl.arange(0, BN)
                valid_k = p < WH * WW
                spot = tl.where(valid_k, (top + p // WW) * WIDTH + left + p % WW, 0)
                k = tl.load(keys + spot[None, :] * DIM + d[:, None], valid_k[None, :], 0)
                k_scale = tl.load(scales + spot, valid_k, 0.0)
                scores = tl.dot(q, k, out_dtype=tl.int32).to(tl.float32)
                scores = scores * (q_scale[:, None] * k_scale[None, :])
                scores = tl.where(valid_k[None, :], scores, -float("inf"))
                new_max = tl.maximum(maximum, tl.max(scores, 1))
                probabilities = tl.exp2(scores - new_max[:, None])
                correction = tl.exp2(maximum - new_max)
                v = tl.load(values + spot[:, None] * DIM + d[None, :], valid_k[:, None], 0)
                # FP16 sums within a step's keys, FP32 across steps.
                acc = acc * correction[:, None] + tl.dot(
                    probabilities.to(tl.float16), v, out_dtype=tl.float16
                ).to(tl.float32)
                denominator = denominator * correction + tl.sum(probabilities, 1)
                maximum = new_max
    _store_output(acc / denominator[:, None], OUT, OUT_SCALE, q_row, valid_q, DIM)


@triton.jit(do_not_specialize=["T"])
def _cross(
    P, Q_WEIGHT, K, V, BIAS, OUT, OUT_SCALE, T, eps,
    HEADS: tl.constexpr, DIM: tl.constexpr, KEYS: tl.constexpr, BT: tl.constexpr,
    BN: tl.constexpr,
):  # fmt: skip
    """RMSNorm of the projected queries P [T, HEADS * DIM], all heads together, and
    attention to KEYS keys [HEADS, KEYS, DIM], to whose scores (for exp2) BIAS is added."""
    t = (tl.program_id(0) * BT + tl.arange(0, BT)).to(tl.int64)
    valid = t < T
    d = tl.arange(0, DIM)
    source = P + t[:, None] * (HEADS * DIM) + d[None, :]
    total = tl.zeros([BT], dtype=tl.float32)
    for head in range(0, HEADS):
        q = tl.load(source + head * DIM, valid[:, None], 0.0).to(tl.float32)
        total += tl.sum(q * q, 1)
    inverse = tl.rsqrt(total / (HEADS * DIM) + eps)[:, None]
    softmax_scale: tl.constexpr = DIM**-0.5 * 1.4426950408889634
    row = t
    for head in range(0, HEADS):
        q = tl.load(source + head * DIM, valid[:, None], 0.0).to(tl.float32)
        q = q * inverse * tl.load(Q_WEIGHT + head * DIM + d)[None, :]
        q = q.to(K.dtype.element_ty)
        maximum = tl.full((BT,), -float("inf"), tl.float32)
        denominator = tl.full((BT,), 0, tl.float32)
        acc = tl.full((BT, DIM), 0, tl.float32)
        for first in range(0, KEYS, BN):
            n = head * KEYS + first + tl.arange(0, BN)
            k = tl.load(K + n[None, :] * DIM + d[:, None])
            v = tl.load(V + n[:, None] * DIM + d[None, :])
            bias = tl.load(BIAS + first + tl.arange(0, BN))[None, :]
            scores = tl.dot(q, k).to(tl.float32) * softmax_scale + bias
            new_max = tl.maximum(maximum, tl.max(scores, 1))
            probabilities = tl.exp2(scores - new_max[:, None])
            correction = tl.exp2(maximum - new_max)
            part = tl.dot(probabilities.to(V.dtype.element_ty), v)
            acc = acc * correction[:, None] + part
            denominator = denominator * correction + tl.sum(probabilities, 1)
            maximum = new_max
        _store_output(acc / denominator[:, None], OUT, OUT_SCALE, row, valid, DIM)
        row += T


def key_planes(frames, heads, span, dim, device):
    """Storage [1, frames, bytes] for the keys of ``frames`` latent frames."""
    size = heads * span * (dim + 4)
    return torch.empty((1, frames, size), dtype=torch.int8, device=device)


def split_planes(planes, heads, span, dim):
    """(the INT8 keys, their scales): views that start at the first frame's."""
    flat = planes.view(-1)
    return flat, flat[heads * span * dim :].view(torch.float32)


def _output(heads, tokens, dim, device):
    return (
        torch.empty((heads, tokens, dim), dtype=torch.int8, device=device),
        torch.empty((heads, tokens), dtype=torch.float32, device=device),
    )


def windowed_attention_int8(
    query, query_scale, key, value, past_key, past_value, slots, *,
    height, width, window,
):  # fmt: skip
    """The attention's output as a Chunked [1, T, heads * dim]. query: INT8 [heads, T,
    dim] with a scale per token; key and value: planes of the same frames, INT8 as in
    ``key_planes`` and FP16 [1, frames, heads * span, dim]; past_key and past_value:
    planes of the KV cache, of which ``slots`` are in use."""
    heads, tokens, dim = query.shape
    span, capacity = height * width, slots.numel()
    frames = tokens // span
    if tokens % span or frames % _BT or past_key.shape[1] < capacity:
        raise ValueError("INT8 attention needs pairs of whole latent frames.")
    if not capacity:
        past_key, past_value = key, value
    output, scale = _output(heads, tokens, dim, query.device)
    size = heads * span * (dim + 4)
    grid = (
        triton.cdiv(height, _BH), triton.cdiv(width, _BW) * (frames // _BT),
        heads,
    )
    with torch.cuda.device(query.device):
        _attend[grid](
            query, query_scale, *split_planes(key, heads, span, dim), value,
            *split_planes(past_key, heads, span, dim), past_value, slots, output, scale,
            height, width, size, size // 4, heads * span * dim,
            QT=frames, CAP=capacity, DIM=dim,
            WH=min(height, window[0]), WW=min(width, window[1]),
            BH=_BH, BW=_BW, BT=_BT, BM=_BH * _BW * _BT, BN=_BN,
            num_warps=_WARPS, num_stages=2,
        )  # fmt: skip
    return Chunked.heads(output, scale)


class PromptKV:
    """The cross-attention's keys and values [1, N, heads, dim] for ``cross_attention``.
    The prompt is padded with hundreds of equal tokens: those with the same key and value
    become one, whose score rises by the logarithm of their number."""

    _STEP = 64

    def __init__(self, key, value):
        rows = torch.cat((key[0].flatten(1), value[0].flatten(1)), 1).float()
        _, group, counts = torch.unique(rows, dim=0, return_inverse=True, return_counts=True)
        count, step = counts.numel(), self._STEP
        self.keys = -(-count // step) * step
        first = torch.full((self.keys,), 0, device=key.device)
        order = torch.arange(group.numel() - 1, -1, -1, device=key.device)
        first[group[order]] = order
        self.bias = torch.full((self.keys,), -float("inf"), device=key.device)
        self.bias[:count] = counts.float().log2()
        self.key = key[0, first].transpose(0, 1).contiguous()
        self.value = value[0, first].transpose(0, 1).contiguous()


def cross_attention(projected, norm, prompt):
    """Attention of norm(projected [1, T, heads * dim]) to a PromptKV, as a Chunked."""
    heads, keys, dim = prompt.key.shape
    tokens = projected.shape[1]
    output, scale = _output(heads, tokens, dim, projected.device)
    with torch.cuda.device(projected.device):
        _cross[(triton.cdiv(tokens, _ROWS),)](
            projected, norm.weight.float(), prompt.key, prompt.value, prompt.bias,
            output, scale, tokens, norm.eps,
            HEADS=heads, DIM=dim, KEYS=keys, BT=_ROWS, BN=PromptKV._STEP, num_warps=4, num_stages=1,
        )  # fmt: skip
    return Chunked.heads(output, scale)
