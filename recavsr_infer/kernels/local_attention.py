# Modified in this fork (2026-12-24): queries and keys are rotated in time once, before the
# attention kernel, instead of in every query tile; the values are the same.
"""ReCaVSR spatial attention: paired query latents, sparse physical KV slots.

The kernel is newly implemented for 6-latent bidirectional prefixes and
2-latent blocks. Temporal visibility is determined solely by the caller's
router. No causal-time mask, ring-position RoPE, or replicated image tiles.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from recavsr_infer.runtime.rope import apply_temporal


@triton.jit
def _rotate_time(
    X, PLANES, POSITIONS, COS, SIN, OUT, HEADS, SPAN,
    batch_stride, token_stride, head_stride,
    TD: tl.constexpr, DIM: tl.constexpr, BT: tl.constexpr,
):  # fmt: skip
    """X's plane PLANES[i] rotated to time POSITIONS[i], in FP32, to the same place in OUT,
    which may be X; empty slots (-1) are skipped."""
    batch = tl.program_id(2).to(tl.int64)
    slot = tl.load(PLANES + tl.program_id(1))
    position = tl.load(POSITIONS + tl.program_id(1))
    rows = (tl.program_id(0) * BT + tl.arange(0, BT)).to(tl.int64)
    valid = rows < SPAN
    pair = tl.arange(0, DIM // 2)
    in_time = pair < TD // 2  # the other channels hold the spatial rotation
    cosine = tl.load(COS + position * (TD // 2) + pair, in_time, 1.0)[None, :]
    sine = tl.load(SIN + position * (TD // 2) + pair, in_time, 0.0)[None, :]
    if slot >= 0:
        place = batch * batch_stride + (slot * SPAN + rows)[:, None] * token_stride
        place += 2 * pair[None, :]
        dtype = OUT.dtype.element_ty
        for _ in range(0, HEADS):
            first = tl.load(X + place, valid[:, None], 0.0).to(tl.float32)
            second = tl.load(X + place + 1, valid[:, None], 0.0).to(tl.float32)
            even = first * cosine - second * sine
            odd = first * sine + second * cosine
            tl.store(OUT + place, even.to(dtype), valid[:, None])
            tl.store(OUT + place + 1, odd.to(dtype), valid[:, None])
            place += head_stride


@triton.jit
def _paired_local(
    Q, CK, CV, PK, PV, SLOTS, OUT, qs0, qs1, qs2, cs0, cs1, cs2, vs0, vs1, vs2,
    ps0, ps1, ps2, pv0, pv1, pv2,
    HEIGHT: tl.constexpr, WIDTH: tl.constexpr, QT: tl.constexpr, CAP: tl.constexpr,
    HEADS: tl.constexpr, DIM: tl.constexpr, WH: tl.constexpr, WW: tl.constexpr,
    BH: tl.constexpr, BW: tl.constexpr, BT: tl.constexpr, BM: tl.constexpr,
    BN: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr,
):  # fmt: skip
    """Queries and keys are already rotated in time."""
    spatial_tile, temporal_tile = tl.program_id(0), tl.program_id(1)
    bh = tl.program_id(2).to(tl.int64)
    batch, head = bh // HEADS, bh % HEADS
    SPAN: tl.constexpr = HEIGHT * WIDTH
    y0 = spatial_tile // triton.cdiv(WIDTH, BW) * BH
    x0 = spatial_tile % triton.cdiv(WIDTH, BW) * BW
    r = tl.arange(0, BM)
    qt = temporal_tile * BT + r // (BH * BW)
    qy = y0 + r // BW % BH
    qx = x0 + r % BW
    good_q = (qt < QT) & (qy < HEIGHT) & (qx < WIDTH)
    qi = qt * SPAN + qy * WIDTH + qx
    d = tl.arange(0, DIM)
    q = tl.load(
        Q + batch * qs0 + qi[:, None] * qs1 + head * qs2 + d[None, :], good_q[:, None], 0
    )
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
            kp, k0, k1, k2 = PK, ps0, ps1, ps2
            vp, v0, v1, v2 = PV, pv0, pv1, pv2
        else:
            slot = plane - CAP
            kp, k0, k1, k2 = CK, cs0, cs1, cs2
            vp, v0, v1, v2 = CV, vs0, vs1, vs2
        # An empty physical slot has no visible keys; skip its entire plane.
        # Current planes remain fully bidirectional for both QT=2 and QT=6.
        if slot >= 0:
            for chunk in range(triton.cdiv(ROWS * COLS, BN)):
                p = chunk * BN + tl.arange(0, BN)
                ky, kx = base_y + p // COLS, base_x + p % COLS
                good_k = (p < ROWS * COLS) & (ky < HEIGHT) & (kx < WIDTH)
                ki = slot * SPAN + ky * WIDTH + kx
                k = tl.load(
                    kp + batch * k0 + ki[None, :] * k1 + head * k2 + d[:, None],
                    good_k[None, :],
                    0,
                )
                score = tl.dot(q, k).to(tl.float32) * (DIM**-0.5 * 1.4426950408889634)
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
                    vp + batch * v0 + ki[:, None] * v1 + head * v2 + d[None, :],
                    good_k[:, None],
                    0,
                )
                acc = acc * correction[:, None] + tl.dot(prob.to(v.dtype), v)
                denominator = denominator * correction + tl.sum(prob, 1)
                maximum = next_max
    output = acc / tl.maximum(denominator[:, None], 1e-20)
    tl.store(
        OUT + ((batch * (QT * SPAN) + qi[:, None]) * HEADS + head) * DIM + d[None, :],
        output,
        good_q[:, None],
    )


_ROWS = 16  # tokens per program of _rotate_time


def paired_attention_eager(
    q, ck, cv, pk, pv, slots, past_positions, query_positions, cos, sin,
    height, width, window_h, window_w, query_tile_h=4, query_tile_w=8, key_tile=64,
    *, reuse_query=False, reuse_past=False,
):  # fmt: skip
    """``paired_attention`` outside torch.compile. ``reuse_query`` and ``reuse_past``: q and
    pk are not needed any more and may be overwritten, which saves GPU memory."""
    if q.device.type != "cuda" or q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("The paired kernel requires CUDA BF16/FP16.")
    if q.shape != ck.shape or q.shape != cv.shape or pk.shape != pv.shape:
        raise ValueError("Q/current KV and past KV shapes disagree.")
    span = height * width
    if height <= 0 or width <= 0 or q.shape[1] % span:
        raise ValueError("Invalid token geometry.")
    frames = q.shape[1] // span
    if frames not in (2, 6) or q.shape[-1] not in (32, 64, 128):
        raise ValueError(
            "The final kernel supports prefix=6 or block=2, head=32/64/128."
        )
    if slots.numel() * span != pk.shape[1] or past_positions.shape != slots.shape:
        raise ValueError("Cache slot metadata mismatch.")
    if query_positions.numel() != frames or cos.shape != sin.shape:
        raise ValueError("Rolling RoPE metadata mismatch.")
    if min(window_h, window_w) <= 0:
        raise ValueError("Spatial windows must be positive.")
    if any(x.stride(-1) != 1 for x in (q, ck, cv, pk, pv)):
        raise ValueError("Head dimensions must be contiguous.")
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    wh, ww = min(height, window_h), min(width, window_w)
    bh, bw, bt = query_tile_h, query_tile_w, 2
    if bh * bw * bt not in (32, 64, 128) or key_tile not in (32, 64, 128):
        raise ValueError("Unsupported kernel tile.")
    batch, _, heads, dim = q.shape
    capacity = slots.numel()
    if not capacity:
        pk, pv = ck, cv

    # Rotate every query and key in time once, not in each of the tiles that load it.
    def rotate(x, planes, positions, reuse):
        output = x if reuse else torch.empty_like(x)
        if output.stride() != x.stride():  # x has gaps: the kernel writes where it reads
            x = x.contiguous()
        _rotate_time[(triton.cdiv(span, _ROWS), planes.numel(), batch)](
            x, planes, positions, cos, sin, output, heads, span, *x.stride()[:3],
            cos.shape[1] * 2, dim, _ROWS, num_warps=4, enable_fp_fusion=False,
        )  # fmt: skip
        return output

    current = torch.arange(frames, dtype=torch.int32, device=q.device)
    q = rotate(q, current, query_positions, reuse_query)
    ck = rotate(ck, current, query_positions, False)
    pk = rotate(pk, slots, past_positions, reuse_past) if capacity else ck
    grid = (
        triton.cdiv(height, bh) * triton.cdiv(width, bw),
        triton.cdiv(frames, bt),
        batch * heads,
    )
    _paired_local[grid](
        q, ck, cv, pk, pv, slots, out,
        *(stride for x in (q, ck, cv, pk, pv) for stride in x.stride()[:3]),
        height, width, frames, capacity, heads, dim, wh, ww,
        bh, bw, bt, bh * bw * bt, key_tile,
        min(height, wh + bh - 1), min(width, ww + bw - 1),
        num_warps=4, num_stages=2, enable_fp_fusion=False,
    )  # fmt: skip
    return out


@torch.library.custom_op("recavsr_local::paired", mutates_args=())
def paired_attention(
    q: torch.Tensor,
    ck: torch.Tensor,
    cv: torch.Tensor,
    pk: torch.Tensor,
    pv: torch.Tensor,
    slots: torch.Tensor,
    past_positions: torch.Tensor,
    query_positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    height: int,
    width: int,
    window_h: int,
    window_w: int,
    query_tile_h: int = 4,
    query_tile_w: int = 8,
    key_tile: int = 64,
) -> torch.Tensor:
    return paired_attention_eager(
        q, ck, cv, pk, pv, slots, past_positions, query_positions, cos, sin,
        height, width, window_h, window_w, query_tile_h, query_tile_w, key_tile,
    )  # fmt: skip


@paired_attention.register_fake
def _fake(
    q,
    ck,
    cv,
    pk,
    pv,
    slots,
    past_positions,
    query_positions,
    cos,
    sin,
    height,
    width,
    window_h,
    window_w,
    query_tile_h=4,
    query_tile_w=8,
    key_tile=64,
):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


def sdpa_attention(
    q,
    ck,
    cv,
    pk,
    pv,
    slots,
    past_positions,
    query_positions,
    cos,
    sin,
    height,
    width,
    window_h,
    window_w,
):
    """Full-spatial SDPA with the router's sparse temporal KV visibility."""
    if window_h < height or window_w < width:
        raise ValueError("SDPA requires a window covering the full spatial grid.")
    span = height * width
    if slots.numel():
        index = slots.clamp_min(0).long()
        past_k = pk.unflatten(1, (-1, span))[:, index].flatten(1, 2)
        past_v = pv.unflatten(1, (-1, span))[:, index].flatten(1, 2)
    else:
        past_k, past_v = pk, pv
    key = torch.cat((past_k, ck), 1)
    value = torch.cat((past_v, cv), 1)
    positions = torch.cat((past_positions, query_positions))
    q = apply_temporal(q, query_positions, cos, sin, span=span)
    key = apply_temporal(key, positions, cos, sin, span=span)
    valid = torch.cat((slots >= 0, torch.ones_like(query_positions, dtype=torch.bool)))
    mask = valid.repeat_interleave(span).view(1, 1, 1, -1)
    return F.scaled_dot_product_attention(
        q.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=mask,
        dropout_p=0.0,
    ).transpose(1, 2)
