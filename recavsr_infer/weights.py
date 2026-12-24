# Modified in this fork (2026-12-21): load_model can leave blocks in CPU memory and
# quantize their linear layers to INT8. 2026-12-24: the LQ projection too.
"""Strict loading of a single, already-merged DiT safetensors checkpoint."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .kernels.int8_conv import Int8LQProj
from .kernels.int8_linear import QUANTIZED_WEIGHTS, quantize_block
from .models.transformer_wan import WanRotaryPosEmbed, WanTransformer3DModel


def make_model(config: dict, *, meta: bool = False) -> WanTransformer3DModel:
    """Build the checkpoint architecture; optional meta initialization avoids duplicate weights."""
    with torch.device("meta" if meta else "cpu"):
        model = WanTransformer3DModel.from_config(config)
        model.lq_proj = model.build_lq_proj()
        model.sr_proj = model.build_sr_proj()
    if meta:
        # RoPE tables are derived, nonpersistent buffers, absent from safetensors.
        # Rebuild them off the meta device before loading checkpoint parameters.
        model.rope = WanRotaryPosEmbed(
            model.config.attention_head_dim,
            model.config.patch_size,
            model.config.rope_max_seq_len,
        )
    return model


def validate_package(root: str | Path) -> None:
    """Check shared inference assets; decoder-specific weights are loaded separately."""
    root = Path(root)
    required = (
        "transformer.safetensors",
        "model_config.json",
        "vae_config.json",
        "prompt.safetensors",
    )
    for name in required:
        path = root / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty model file: {path}")
    # Inspect tensor headers before allocating the checkpoint.
    with safe_open(root / "transformer.safetensors", framework="pt") as stream:
        keys = list(stream.keys())
    if any(".lora_" in key or key.endswith((".lora_A", ".lora_B")) for key in keys):
        raise ValueError(
            "Adapter tensors are not supported; use a pre-merged checkpoint."
        )
    for prefix in ("blocks.", "lq_proj.", "sr_proj."):
        if not any(key.startswith(prefix) for key in keys):
            raise ValueError(f"DiT checkpoint is missing {prefix} parameters.")


def block_profile(
    root: str | Path, *, int8_linear: bool = False
) -> tuple[int, list[str]]:
    """(bytes of one transformer block, the KV router's action per block). The weights
    are BF16, or with ``int8_linear`` INT8 where quantize_block stores them so."""
    root = Path(root)
    config = json.loads((root / "model_config.json").read_text())
    actions = config["static_kv_router"]["layer_actions"]
    with safe_open(root / "transformer.safetensors", framework="pt") as stream:
        size = 0
        for key in stream.keys():
            if key.startswith("blocks."):
                shape = stream.get_slice(key).get_shape()
                quantized = int8_linear and key.split(".", 2)[2] in QUANTIZED_WEIGHTS
                # INT8 weights have an FP32 scale per output channel.
                size += (
                    math.prod(shape) + 4 * shape[0]
                    if quantized
                    else 2 * math.prod(shape)
                )
    return size // len(actions), actions


def load_model(
    model_dir: str | Path,
    *,
    device="cuda:0",
    cpu_blocks=(),
    int8_linear=False,
    int8_lq_proj=False,
) -> WanTransformer3DModel:
    """Load one complete checkpoint strictly; no adapter merging or key rewriting.

    The transformer blocks in ``cpu_blocks`` stay in CPU memory (for BlockStreamer).
    ``int8_linear`` quantizes the blocks' linear layers, on the GPU, and
    ``int8_lq_proj`` the projection of the LQ frames.
    """
    root = Path(model_dir)
    validate_package(root)
    config = json.loads((root / "model_config.json").read_text())
    model = make_model(config, meta=True)
    state = load_file(root / "transformer.safetensors")
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model = model.to(dtype=torch.bfloat16).eval().requires_grad_(False)
    if int8_linear:
        for index, block in enumerate(model.blocks):
            quantize_block(block.to(device))
            if index in cpu_blocks:
                block.to("cpu")
        torch.cuda.empty_cache()
    if int8_lq_proj:
        model.lq_proj = Int8LQProj(model.lq_proj.to(device))
        torch.cuda.empty_cache()
    cpu_blocks = {index: model.blocks[index] for index in cpu_blocks}
    for index in cpu_blocks:
        model.blocks[index] = torch.nn.Identity()
    model.to(device=device)
    for index, block in cpu_blocks.items():
        model.blocks[index] = block
    return model
