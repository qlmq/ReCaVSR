# Modified in this fork (2026-12-21): blocks may stream their weights and KV caches from
# CPU memory (offload.py), the input may be an LQBlock, temporaries are freed sooner,
# eager blocks use fused kernels, and linear layers and attention may be INT8. 2026-12-24:
# a path of its own for INT8 attention, an INT8 LQ projection, and contiguous tokens.
# 2027-01-01: INT8 attention in CUDA C; what the prompt gives comes with the model
# (weights.py); in INT8, one matrix product for the noise and the last latents.
"""Pure-tensor transformer blocks with per-video rolling state outside compile."""

from __future__ import annotations

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from ..kernels.dit_attention import HeadNorms, TileAttention, squares_of
from ..kernels.fused import add_gated, can_rotate, modulate, rotate
from ..kernels.int8_conv import Int8LQProj
from ..kernels.int8_linear import Int8Linear, dequantize, quantize
from ..kernels.local_attention import (
    paired_attention,
    paired_attention_eager,
    sdpa_attention,
)
from ..kernels.native_norm import native_layer_norm, native_rms_norm
from ..video import LQBlock
from .cache import FixedKVCache, PlaneCache
from .constants import (
    BODY_LATENT_FRAMES,
    BODY_RGB_FRAMES,
    DEFAULT_SPATIAL_WINDOW,
    PREFIX_LATENT_FRAMES,
    PREFIX_RGB_FRAMES,
    SPATIAL_TOKEN_STRIDE,
    VAE_SPATIAL_STRIDE,
)
from .rope import RollingRoPE, apply_rotary


class PreparedBlock(nn.Module):
    """Compile-friendly block: fixed conditioning inside, mutable KV state outside."""

    def __init__(
        self,
        block,
        conditioning,
        rope,
        *,
        window=DEFAULT_SPATIAL_WINDOW,
        native_norms=False,
        int8_attention=False,
    ):
        super().__init__()
        self.block = block
        self.int8_linear = isinstance(block.ffn.net[2], Int8Linear)
        self.int8_attention = int8_attention
        self.height, self.width = rope.height, rope.width
        self.window = tuple(window)
        self.native_norms = native_norms
        self.reuse_past = False  # past keys are a copy, loaded for this block only
        # Window and grid dimensions are in tokens. A covering window uses SDPA.
        self.local = self.height > window[0] or self.width > window[1]
        # The released model uses one fixed timestep and prompt for the whole video.
        modulation = (
            block.scale_shift_table.unsqueeze(0) + conditioning.timestep_proj.float()
        )
        self.register_buffer("modulation", modulation)
        # norm2 in FP32, where the INT8 kernels include it.
        self.cross_weight = self.cross_bias = None
        if self.int8_linear:
            self.cross_weight, self.cross_bias = (
                x.detach().to(torch.float32, copy=True)
                for x in (block.norm2.weight, block.norm2.bias)
            )
        if int8_attention:
            self.norms = HeadNorms(block.attn1.norm_q, block.attn1.norm_k)
            return
        self.register_buffer("cross_k", block.attn2.prompt_key)
        self.register_buffer("cross_v", block.attn2.prompt_value)
        self.register_buffer("spatial_cos", rope.spatial_cos)
        self.register_buffer("spatial_sin", rope.spatial_sin)
        self.register_buffer("temporal_cos", rope.temporal_cos)
        self.register_buffer("temporal_sin", rope.temporal_sin)

    def layer_norm(self, module, x):
        if isinstance(module, nn.Identity):
            return x
        if self.native_norms:
            return native_layer_norm(x, module.weight, module.bias, module.eps)
        return module(x)

    def rms_norm(self, module, x):
        return (
            native_rms_norm(x, module.weight, module.eps)
            if self.native_norms
            else module(x)
        )

    def spatial(self, x):
        shape = x.shape
        x = x.reshape(shape[0], -1, self.height * self.width, shape[2], shape[3])
        if shape[0] == 1 and can_rotate(x[0], self.spatial_cos[0], self.spatial_sin[0]):
            return rotate(x[0], self.spatial_cos[0], self.spatial_sin[0]).view(shape)
        return apply_rotary(x, self.spatial_cos, self.spatial_sin).reshape(shape)

    def modulated(self, module, hidden, scale, shift):
        """LayerNorm and modulation: a tensor, or the input of an Int8Linear."""
        if self.int8_linear:
            factor, add = (1 + scale).reshape(-1), shift.reshape(-1)
            return quantize(hidden, (module.eps, factor, add))
        normed = self.layer_norm(module, hidden.float())
        return modulate(normed, scale, shift, hidden.dtype)

    def add(self, module, x, hidden, gate=None):
        """hidden + module(x) * gate, for the last linear layer of an attention or FFN;
        INT8 layers do it all in one kernel."""
        if self.int8_linear:
            return module(x, residual=hidden, gate=None if gate is None else gate.reshape(-1))
        if gate is None:
            return hidden + module(x)
        return add_gated(hidden, module(x), gate)

    def project(self, layer, x):
        """layer(x), and the sums of the squares of its heads."""
        if self.int8_linear:  # in the same kernel
            squares = torch.empty(x.shape[1], layer.out_features // 128, device=x.values.device)
            return layer(x, squares=squares), squares
        x = layer(x)
        return x, squares_of(x)

    def forward_int8(self, hidden, attention, past):
        """``forward`` with INT8 attention, a TileAttention. ``past``: the KV planes kept of
        the last frames; returns those of the new frames, too."""
        b = self.block
        shift, scale, gate, cshift, cscale, cgate = [
            part.squeeze(2) for part in self.modulation.chunk(6, dim=2)
        ]
        a = b.attn1
        norm = self.modulated(b.norm1, hidden, scale, shift)
        if a.fused_projections:
            projected, squares = self.project(a.to_qkv, norm)
        else:
            projected = torch.cat((a.to_q(norm), a.to_k(norm), a.to_v(norm)), -1)
            squares = squares_of(projected)
        del norm
        query, query_scale, planes = attention.prepare(projected, squares, self.norms)
        del projected
        out = attention.attend(query, query_scale, planes + past)
        del query, query_scale
        out = out if self.int8_linear else dequantize(out)
        hidden = self.add(a.to_out[0], out, hidden, gate)
        a = b.attn2
        out = attention.cross(*self.project(a.to_q, self.cross_norm(hidden)), a.prompt)
        out = out if self.int8_linear else dequantize(out)
        hidden = self.add(a.to_out[0], out, hidden)
        del out
        norm = self.modulated(b.norm3, hidden, cscale, cshift)
        return self.ffn(norm, hidden, cgate), planes

    def cross_norm(self, hidden):
        """norm2: a tensor, or the input of an Int8Linear."""
        norm = self.block.norm2
        if self.int8_linear:
            return quantize(hidden, (norm.eps, self.cross_weight, self.cross_bias))
        if self.native_norms or torch.compiler.is_compiling():
            return self.layer_norm(norm, hidden.float()).to(hidden.dtype)
        # It computes in FP32 also for BF16 tensors: the same values.
        return F.layer_norm(
            hidden, norm.normalized_shape, norm.weight, norm.bias, norm.eps
        )

    def forward(
        self, hidden, past_key, past_value, slots, past_positions, query_positions
    ):
        """Return hidden states and spatially rotated KV for future chunks."""
        # Temporal RoPE is applied inside attention, relative to the rolling origin;
        # it must not be baked into the persistent KV cache.
        b = self.block
        shift, scale, gate, cshift, cscale, cgate = [
            part.squeeze(2) for part in self.modulation.chunk(6, dim=2)
        ]
        norm = self.modulated(b.norm1, hidden, scale, shift)
        a = b.attn1
        if a.fused_projections:
            q, k, v = a.to_qkv(norm).chunk(3, -1)
        else:
            q, k, v = a.to_q(norm), a.to_k(norm), a.to_v(norm)
        q = self.spatial(self.rms_norm(a.norm_q, q).unflatten(2, (a.heads, -1)))
        k = self.spatial(self.rms_norm(a.norm_k, k).unflatten(2, (a.heads, -1)))
        v = v.unflatten(2, (a.heads, -1))
        attention = paired_attention if self.local else sdpa_attention
        if self.local and not torch.compiler.is_compiling():
            attention = partial(
                paired_attention_eager, reuse_query=True, reuse_past=self.reuse_past
            )
        out = attention(
            q,
            k,
            v,
            past_key,
            past_value,
            slots,
            past_positions,
            query_positions,
            self.temporal_cos,
            self.temporal_sin,
            self.height,
            self.width,
            *self.window,
        )
        del norm
        hidden = self.add(a.to_out[0], out.flatten(2), hidden, gate)
        del q, out
        a = b.attn2
        q = self.rms_norm(a.norm_q, a.to_q(self.cross_norm(hidden)))
        q = q.unflatten(2, (a.heads, -1))
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            self.cross_k.transpose(1, 2),
            self.cross_v.transpose(1, 2),
            dropout_p=0.0,
        ).transpose(1, 2)
        hidden = self.add(a.to_out[0], out.flatten(2), hidden)
        del q, out
        norm = self.modulated(b.norm3, hidden, cscale, cshift)
        return self.ffn(norm, hidden, cgate), k, v

    def ffn(self, x, hidden, gate):
        """hidden + ffn(x) * gate."""
        if torch.compiler.is_compiling():
            return add_gated(hidden, self.block.ffn(x), gate)
        expand, _, project = self.block.ffn.net
        if self.int8_linear:  # the first layer includes the activation
            return self.add(project, expand(x), hidden, gate)
        # The same as the module, with the activation in place: its input and
        # output, 14336 wide, were the largest tensors of a block.
        inner = torch._C._nn.gelu_(expand.proj(x), approximate="tanh")
        return self.add(project, inner, hidden, gate)


class LatentTokens(nn.Module):
    """patch_embedding(noise) + sr_proj(patch_embedding(last latents)) in one matrix product
    instead of two that are 3072 wide and more; for INT8 inference, as it rounds otherwise."""

    def __init__(self, model):
        super().__init__()
        embed, project = model.patch_embedding, model.sr_proj
        weight, bias = embed.weight.double().flatten(1), embed.bias.double()
        turn = project.weight.double()
        weight = torch.cat((weight, turn @ weight), 1)
        bias = bias + turn @ bias + project.bias.double()
        self.register_buffer("weight", weight.to(embed.weight.dtype))
        self.register_buffer("bias", bias.to(embed.weight.dtype))

    def forward(self, noise, latents):
        both = torch.cat((noise.to(self.weight.dtype), latents), 1)
        both = both.unflatten(4, (-1, 2)).unflatten(3, (-1, 2))  # [B,C,T,H,2,W,2]
        both = both.permute(0, 2, 3, 5, 1, 4, 6).flatten(4).flatten(1, 3)
        return F.linear(both, self.weight, self.bias)


class TransformerSession:
    """State for one video: LQ convolution history, routed KV, and recycled latents.

    Call step consecutively on the prefix and body chunks. Construct a new session
    for a new video or geometry; attention chunks are never independent clips.
    """

    @torch.inference_mode()
    def __init__(
        self,
        model,
        height,
        width,
        *,
        seed=42,
        window=DEFAULT_SPATIAL_WINDOW,
        compile_blocks=False,
        compile_mode="default",
        native_norms=False,
        streamer=None,
        stream_kv=False,
        int8_attention=False,
    ):
        if (
            height % SPATIAL_TOKEN_STRIDE
            or width % SPATIAL_TOKEN_STRIDE
            or min(height, width) < SPATIAL_TOKEN_STRIDE
        ):
            raise ValueError("Transformer geometry must be a positive multiple of 32.")
        if len(window) != 2 or min(window) < 1:
            raise ValueError("Spatial windows must be positive.")
        router = model._static_kv_router
        if router is None or len(router.layer_actions) != len(model.blocks):
            raise ValueError(
                "A static KV router action is required for every DiT block."
            )
        self.model, self.height, self.width = model, height, width
        self.use_cudagraphs = compile_blocks and compile_mode in (
            "reduce-overhead",
            "max-autotune",
        )
        self.device = model.patch_embedding.weight.device
        self.dtype = model.patch_embedding.weight.dtype
        self.rope = RollingRoPE(
            model.config.attention_head_dim,
            height // SPATIAL_TOKEN_STRIDE,
            width // SPATIAL_TOKEN_STRIDE,
            device=self.device,
        )
        self.conditioning = model.conditioning  # of the prompt, see load_model
        if compile_blocks and (
            int8_attention or isinstance(model.blocks[0].ffn.net[2], Int8Linear)
        ):
            raise ValueError("INT8 blocks cannot be compiled.")
        self.int8_attention = int8_attention
        if int8_attention:
            grid = self.rope.height, self.rope.width
            own = model.blocks[0].attn1
            eps = own.norm_q.eps, own.norm_k.eps
            self.attention = TileAttention(*grid, window, self.rope.pairs, eps, self.device)
        self.streamer = streamer if streamer is not None else ()
        self.cores = []
        for index, block in enumerate(model.blocks):
            if index in self.streamer:  # the weights of the norms are used here
                self.streamer.enter(index)
            self.cores.append(
                PreparedBlock(
                    block,
                    self.conditioning,
                    self.rope,
                    window=window,
                    native_norms=native_norms,
                    int8_attention=int8_attention,
                ).eval()
            )
            if index in self.streamer:
                self.streamer.leave(index)
        if compile_blocks:
            # Finite signatures: prefix, capacities 0/1/2/4/6 and distinct fill states.
            torch._dynamo.config.recompile_limit = 64
            self.cores = [
                torch.compile(
                    b,
                    fullgraph=True,
                    dynamic=False,
                    options={
                        **torch._inductor.list_mode_options(compile_mode),
                        "emulate_precision_casts": True,
                    },
                )
                for b in self.cores
            ]
        cache = PlaneCache if int8_attention else FixedKVCache
        self.caches = [
            cache(
                a,
                initial=router.anchor_initial_index,
                stride=router.anchor_stride_latents,
                anchors=router.anchor_capacity_latents,
            )
            for a in router.layer_actions
        ]
        if stream_kv:
            streamer.stream_caches(self.caches)
            for core in self.cores:
                core.reuse_past = True
        self.latent_tokens = LatentTokens(model) if self.cores[0].int8_linear else None
        self.lq_state = model.lq_proj.create_streaming_state()
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.latent_offset, self.previous_latents = 0, None

    @torch.inference_mode()
    def step(
        self, lq: torch.Tensor, *, noise: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Consume [1,3,T,H,W] normalized RGB (a tensor or an LQBlock) and return
        the next latent block."""
        if self.use_cudagraphs:
            torch.compiler.cudagraph_mark_step_begin()
        frames = PREFIX_LATENT_FRAMES if self.latent_offset == 0 else BODY_LATENT_FRAMES
        expected_rgb = PREFIX_RGB_FRAMES if self.latent_offset == 0 else BODY_RGB_FRAMES
        if lq.shape != (1, 3, expected_rgb, self.height, self.width):
            raise ValueError(
                f"Expected LQ block [1,3,{expected_rgb},{self.height},{self.width}]."
            )
        shape = (
            1,
            self.model.config.in_channels,
            frames,
            self.height // VAE_SPATIAL_STRIDE,
            self.width // VAE_SPATIAL_STRIDE,
        )
        if noise is None:
            noise = torch.randn(
                shape, generator=self.generator, device=self.device, dtype=torch.float32
            )
        if (
            noise.shape != shape
            or noise.dtype != torch.float32
            or noise.device != self.device
        ):
            raise ValueError(
                "Explicit noise must match the block in FP32 on the model device."
            )
        m = self.model
        recycle = (
            torch.zeros_like(noise, dtype=self.dtype)
            if self.previous_latents is None
            else self.previous_latents
        )
        if self.latent_tokens is not None:
            hidden = self.latent_tokens(noise, recycle)
        else:
            # Contiguous tokens: added to a transposed view, every block's tokens would keep
            # that layout, which the fused kernels do not take (the values are the same).
            hidden = m.patch_embedding(noise.to(self.dtype)).flatten(2).transpose(1, 2)
            hidden = hidden.contiguous()
        if isinstance(m.lq_proj, Int8LQProj):
            hidden = m.lq_proj.forward_streaming(lq, self.lq_state, residual=hidden)
        else:
            hidden = hidden + m.lq_proj.forward_streaming(
                lq.tensor(self.dtype)
                if isinstance(lq, LQBlock)
                else lq.to(self.device, self.dtype),
                self.lq_state,
            )
        if self.latent_offset == 0:
            # The first block's projection takes more memory than anything after it;
            # what it leaves cached does not fit the blocks' tensors.
            torch.cuda.empty_cache()
        if self.latent_tokens is None:
            hidden = hidden + m.sr_proj(
                m.patch_embedding(recycle).flatten(2).transpose(1, 2)
            )
        if self.int8_attention:
            self.attention.start(self.latent_offset, frames)
        else:
            origin, positions = self.rope.positions(self.latent_offset, frames)
            dummy = hidden.unflatten(2, (m.config.num_attention_heads, -1))
        for index, (core, cache) in enumerate(zip(self.cores, self.caches)):
            if index in self.streamer:
                self.streamer.enter(index)
            if self.int8_attention:
                hidden, kv = core.forward_int8(hidden, self.attention, cache.planes())
            else:
                history = cache.history(dummy, origin=origin)
                hidden, *kv = core(hidden, *history, positions)
                del history
            if index in self.streamer:
                self.streamer.leave(index)
            if self.int8_attention:
                cache.commit(kv, start=self.latent_offset)
            else:
                cache.commit(*kv, frames=frames, start=self.latent_offset)
            del kv  # not beside the next block's
        shift, scale = (
            m.scale_shift_table.unsqueeze(0) + self.conditioning.temb.unsqueeze(2)
        ).chunk(2, 2)
        normed = m.norm_out(hidden.float())
        hidden = modulate(normed, scale.squeeze(2), shift.squeeze(2), self.dtype)
        hidden = m.proj_out(hidden)
        pt, ph, pw = m.config.patch_size
        prediction = hidden.reshape(
            1,
            frames,
            self.height // SPATIAL_TOKEN_STRIDE,
            self.width // SPATIAL_TOKEN_STRIDE,
            pt,
            ph,
            pw,
            -1,
        )
        prediction = (
            prediction.permute(0, 7, 1, 4, 2, 5, 3, 6)
            .flatten(6, 7)
            .flatten(4, 5)
            .flatten(2, 3)
        )
        result = noise - prediction.float()
        # Own the recycle buffer across steps, including CUDA-graph output reuse.
        self.previous_latents = (
            result[:, :, -BODY_LATENT_FRAMES:].to(self.dtype).clone()
        )
        self.latent_offset += frames
        return result
