# Added in this fork (2026-12-21). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE).
"""INT8 variant of the paired spatial attention (``--dit-attention int8``).

The same windows, KV slots and temporal rotary positions as ``local_attention``, with
INT8 queries and keys (one scale per token and head, so the dot products are exact
integers) and FP16 probabilities and values. GeForce Ada tensor cores run these at
twice the rate of BF16 with an FP32 accumulator. Unlike there, keys are rotated in
time once per block instead of once per query tile. Not bit-identical.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Query tile (height, width; two latent frames) and keys per step: the fastest on an
# RTX 4070 Ti Super at 1080p.
_BH, _BW, _BT, _BN = 4, 8, 2, 64
_ROWS = 16  # tokens per program of _rotate_quantize


@triton.jit
def _rotate_quantize(
    X, SLOTS, POSITIONS, COS, SIN, OUT, SCALE, HEADS, SPAN, FIRST, TOTAL,
    token_stride, head_stride,
    TD: tl.constexpr, DIM: tl.constexpr, BT: tl.constexpr,
):  # fmt: skip
    """Plane p of the output, X's plane SLOTS[p] rotated to time POSITIONS[p], goes to
    OUT[head, (FIRST + p) * SPAN:]; empty slots (-1) are skipped."""
    plane = tl.program_id(1)
    slot = tl.load(SLOTS + plane)
    position = tl.load(POSITIONS + plane)
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    valid = rows < SPAN
    pair = tl.arange(0, DIM // 2)
    in_time = pair < TD // 2  # the other channels hold the spatial rotation
    cosine = tl.load(COS + position * (TD // 2) + pair, in_time, 1.0)[None, :]
    sine = tl.load(SIN + position * (TD // 2) + pair, in_time, 0.0)[None, :]
    if slot >= 0:
        tokens = (slot * SPAN + rows).to(tl.int64)
        source = X + tokens[:, None] * token_stride + 2 * pair[None, :]
        for head in range(0, HEADS):
            first = tl.load(source, valid[:, None], 0.0).to(tl.float32)
            second = tl.load(source + 1, valid[:, None], 0.0).to(tl.float32)
            even = first * cosine - second * sine
            odd = first * sine + second * cosine
            largest = tl.maximum(tl.max(tl.abs(even), 1), tl.max(tl.abs(odd), 1))
            scale = tl.maximum(largest, 1e-12) / 127.0
            inverse = (1.0 / scale)[:, None]
            even = even * inverse
            odd = odd * inverse
            # Round half away from zero (the conversion truncates).
            even = tl.where(even >= 0, even + 0.5, even - 0.5).to(tl.int8)
            odd = tl.where(odd >= 0, odd + 0.5, odd - 0.5).to(tl.int8)
            row = head.to(tl.int64) * TOTAL + (FIRST + plane) * SPAN + rows
            target = OUT + row[:, None] * DIM + 2 * pair[None, :]
            tl.store(target, even, valid[:, None])
            tl.store(target + 1, odd, valid[:, None])
            tl.store(SCALE + row, scale, valid)
            source += head_stride


@triton.jit
def _attend(
    Q, Q_SCALE, K, K_SCALE, CV, PV, SLOTS, OUT, vs1, vs2, pv1, pv2,
    HEIGHT: tl.constexpr, WIDTH: tl.constexpr, QT: tl.constexpr, CAP: tl.constexpr,
    HEADS: tl.constexpr, DIM: tl.constexpr, WH: tl.constexpr, WW: tl.constexpr,
    BH: tl.constexpr, BW: tl.constexpr, BT: tl.constexpr, BM: tl.constexpr,
    BN: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr,
):  # fmt: skip
    spatial_tile, temporal_tile = tl.program_id(0), tl.program_id(1)
    head = tl.program_id(2).to(tl.int64)
    SPAN = HEIGHT * WIDTH
    y0 = spatial_tile // triton.cdiv(WIDTH, BW) * BH
    x0 = spatial_tile % triton.cdiv(WIDTH, BW) * BW
    r = tl.arange(0, BM)
    qt = temporal_tile * BT + r // (BH * BW)
    qy = y0 + r // BW % BH
    qx = x0 + r % BW
    good_q = (qt < QT) & (qy < HEIGHT) & (qx < WIDTH)
    qi = qt * SPAN + qy * WIDTH + qx
    d = tl.arange(0, DIM)
    q_row = head * QT * SPAN + qi
    q = tl.load(Q + q_row[:, None] * DIM + d[None, :], good_q[:, None], 0)
    q_scale = tl.load(Q_SCALE + q_row, good_q, 0.0) * (DIM**-0.5 * 1.4426950408889634)
    top = tl.minimum(tl.maximum(qy - WH // 2, 0), HEIGHT - WH)
    left = tl.minimum(tl.maximum(qx - WW // 2, 0), WIDTH - WW)
    base_y = tl.minimum(tl.maximum(y0 - WH // 2, 0), HEIGHT - WH)
    base_x = tl.minimum(tl.maximum(x0 - WW // 2, 0), WIDTH - WW)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denominator = tl.full((BM,), 0, tl.float32)
    acc = tl.full((BM, DIM), 0, tl.float32)
    for plane in range(CAP + QT):
        if plane < CAP:
            slot = tl.load(SLOTS + plane)
            values, v1, v2 = PV, pv1, pv2
        else:
            slot = plane - CAP
            values, v1, v2 = CV, vs1, vs2
        if slot >= 0:
            for chunk in range(triton.cdiv(ROWS * COLS, BN)):
                p = chunk * BN + tl.arange(0, BN)
                ky, kx = base_y + p // COLS, base_x + p % COLS
                good_k = (p < ROWS * COLS) & (ky < HEIGHT) & (kx < WIDTH)
                spot = ky * WIDTH + kx
                k_row = (head * (CAP + QT) + plane) * SPAN + spot
                k = tl.load(K + k_row[None, :] * DIM + d[:, None], good_k[None, :], 0)
                k_scale = tl.load(K_SCALE + k_row, good_k, 0.0)
                score = tl.dot(q, k, out_dtype=tl.int32).to(tl.float32)
                score = score * (q_scale[:, None] * k_scale[None, :])
                allowed = (
                    good_q[:, None]
                    & good_k[None, :]
                    & (ky[None, :] >= top[:, None])
                    & (ky[None, :] < top[:, None] + WH)
                    & (kx[None, :] >= left[:, None])
                    & (kx[None, :] < left[:, None] + WW)
                )
                score = tl.where(allowed, score, -float("inf"))
                next_max = tl.maximum(maximum, tl.max(score, 1))
                safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
                prob = tl.exp2(score - safe_max[:, None])
                correction = tl.exp2(maximum - safe_max)
                v = tl.load(
                    values + (slot * SPAN + spot)[:, None] * v1 + head * v2 + d[None, :],
                    good_k[:, None],
                    0,
                )
                # FP16 sums within a step's keys, FP32 across steps.
                part = tl.dot(prob.to(tl.float16), v, out_dtype=tl.float16)
                acc = acc * correction[:, None] + part.to(tl.float32)
                denominator = denominator * correction + tl.sum(prob, 1)
                maximum = next_max
    output = acc / tl.maximum(denominator[:, None], 1e-20)
    tl.store(OUT + (qi[:, None] * HEADS + head) * DIM + d[None, :], output, good_q[:, None])


def _planes(x, slots, positions, cos, sin, out, scale, span, first):
    _rotate_quantize[(triton.cdiv(span, _ROWS), slots.numel())](
        x, slots, positions, cos, sin, out, scale, x.shape[2], span, first, out.shape[1],
        x.stride(1), x.stride(2), 2 * cos.shape[1], x.shape[3], _ROWS, num_warps=4,
    )  # fmt: skip


def paired_attention_int8(
    q, ck, cv, pk, pv, slots, past_positions, query_positions, cos, sin,
    height, width, window_h, window_w,
):  # fmt: skip
    """``paired_attention`` with FP16 values (``cv`` and the cached ``pv``) and a batch
    of one; also for windows that cover the whole frame."""
    batch, tokens, heads, dim = q.shape
    span = height * width
    frames, capacity = tokens // span, slots.numel()
    if not q.is_cuda or batch != 1 or tokens % span or frames % _BT:
        raise ValueError("INT8 attention needs one CUDA video in pairs of latent frames.")
    if q.shape != ck.shape or q.shape != cv.shape or pk.shape != pv.shape:
        raise ValueError("Q/current KV and past KV shapes disagree.")
    if pk.shape[1] != capacity * span or query_positions.numel() != frames:
        raise ValueError("Cache slot metadata mismatch.")
    if cv.dtype != torch.float16 or (capacity and pv.dtype != torch.float16):
        raise ValueError("INT8 attention needs FP16 values.")
    if any(x.stride(-1) != 1 for x in (q, ck, cv, pk, pv)):
        raise ValueError("Head dimensions must be contiguous.")
    if not capacity:
        pv = cv
    device = q.device

    def storage(planes):
        rows = (heads, planes * span)
        return (
            torch.empty((*rows, dim), dtype=torch.int8, device=device),
            torch.empty(rows, dtype=torch.float32, device=device),
        )

    window_h, window_w = min(height, window_h), min(width, window_w)
    out = torch.empty(q.shape, dtype=q.dtype, device=device)
    with torch.cuda.device(device):
        current = torch.arange(frames, dtype=torch.int32, device=device)
        queries, q_scale = storage(frames)
        keys, k_scale = storage(capacity + frames)
        _planes(q, current, query_positions, cos, sin, queries, q_scale, span, 0)
        _planes(ck, current, query_positions, cos, sin, keys, k_scale, span, capacity)
        if capacity:
            _planes(pk, slots, past_positions, cos, sin, keys, k_scale, span, 0)
        grid = (
            triton.cdiv(height, _BH) * triton.cdiv(width, _BW),
            triton.cdiv(frames, _BT),
            heads,
        )
        _attend[grid](
            queries, q_scale, keys, k_scale, cv, pv, slots, out,
            cv.stride(1), cv.stride(2), pv.stride(1), pv.stride(2),
            height, width, frames, capacity, heads, dim, window_h, window_w,
            _BH, _BW, _BT, _BH * _BW * _BT, _BN,
            min(height, window_h + _BH - 1), min(width, window_w + _BW - 1),
            num_warps=4, num_stages=2,
        )  # fmt: skip
    return out
