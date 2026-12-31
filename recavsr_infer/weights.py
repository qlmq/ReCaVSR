# Modified in this fork (2026-12-21): load_model can leave blocks in CPU memory and
# quantize their linear layers to INT8. 2026-12-24: the LQ projection too. 2027-01-01: the
# layers for the prompt run while loading, and are dropped; the weights go straight from the
# file to the GPU.
"""Strict loading of a single, already-merged DiT safetensors checkpoint."""

from __future__ import annotations

import json
import math
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import init
from torch.overrides import TorchFunctionMode

from .kernels.dit_attention import PromptKV
from .kernels.int8_conv import Int8LQProj
from .kernels.int8_linear import QUANTIZED_WEIGHTS, quantize_block
from .models.transformer_wan import WanTransformer3DModel
from .runtime.constants import INFERENCE_TIMESTEP


class Uninitialized(TorchFunctionMode):
    """Layers made with this do not start with random numbers, for those that a checkpoint
    replaces anyway: 0.3 s for FlashDecoder, and on the meta device it would import SymPy."""

    def __torch_function__(self, function, types, args=(), kwargs=None):
        if function in (init.kaiming_uniform_, init.uniform_, init.normal_):
            return kwargs["tensor"]
        if function is torch.randn:
            function = torch.empty
        return function(*args, **(kwargs or {}))


def make_model(config: dict, *, meta: bool = False) -> WanTransformer3DModel:
    """Build the checkpoint architecture; optional meta initialization avoids duplicate weights."""
    with torch.device("meta" if meta else "cpu"), Uninitialized():
        model = WanTransformer3DModel.from_config(config)
        model.lq_proj = model.build_lq_proj()
        model.sr_proj = model.build_sr_proj()
    return model


def read_header(path):
    """({name: dtype, shape and place of a tensor}, where the data begins) of a safetensors
    file."""
    with open(path, "rb") as file:
        begin = 8 + int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(begin - 8))
    header.pop("__metadata__", None)
    return header, begin


def validate_package(root: str | Path) -> list[str]:
    """Check shared inference assets; decoder-specific weights are loaded separately.
    Returns the names of the DiT's tensors."""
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
    keys = list(read_header(root / "transformer.safetensors")[0])
    if any(".lora_" in key or key.endswith((".lora_A", ".lora_B")) for key in keys):
        raise ValueError(
            "Adapter tensors are not supported; use a pre-merged checkpoint."
        )
    for prefix in ("blocks.", "lq_proj.", "sr_proj."):
        if not any(key.startswith(prefix) for key in keys):
            raise ValueError(f"DiT checkpoint is missing {prefix} parameters.")
    return keys


_ONLY_PROMPT = "attn2.to_k", "attn2.to_v", "attn2.norm_k"  # layers
_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
_PIECE, _THREADS = 8 << 20, 8  # bytes read at a time, by so many threads


def block_profile(
    root: str | Path, *, int8_linear: bool = False
) -> tuple[int, list[str]]:
    """(bytes of one transformer block of load_model, the KV router's action per block).
    The weights are BF16, or with ``int8_linear`` INT8 where quantize_block stores them so."""
    root = Path(root)
    config = json.loads((root / "model_config.json").read_text())
    actions = config["static_kv_router"]["layer_actions"]
    size = 0
    for key, entry in read_header(root / "transformer.safetensors")[0].items():
        if key.startswith("blocks.") and ".".join(key.split(".")[2:4]) not in _ONLY_PROMPT:
            shape = entry["shape"]
            quantized = int8_linear and key.split(".", 2)[2] in QUANTIZED_WEIGHTS
            # INT8 weights have an FP32 scale per output channel.
            size += math.prod(shape) + 4 * shape[0] if quantized else 2 * math.prod(shape)
    return size // len(actions), actions


def read_tensors(path, groups, device):
    """Yield {name: tensor on the GPU} for each of ``groups``, lists of names of tensors in a
    safetensors file. Threads read it in pieces, two groups ahead, and copy them to the GPU.
    (safetensors itself maps the file into memory: that was 3 times slower, and Windows
    wants to be able to commit twice the file's size for it.)"""
    header, begin = read_header(path)
    own = threading.local()

    def copy(target, offset, ready):
        """Fill ``target``, bytes on the GPU, from ``offset`` in the file on."""
        if not hasattr(own, "file"):
            own.file, own.stream = open(path, "rb", buffering=0), torch.cuda.Stream(device)
            own.host = torch.empty(_PIECE, dtype=torch.uint8, pin_memory=True)
        host, done = own.host[: len(target)], 0
        view = memoryview(host.numpy())
        own.file.seek(offset)
        while done < len(view):
            count = own.file.readinto(view[done:])
            if not count:
                raise ValueError(f"{path} is shorter than its header says.")
            done += count
        with torch.inference_mode(), torch.cuda.stream(own.stream):
            own.stream.wait_event(ready)
            target.copy_(host, non_blocking=True)
        own.stream.synchronize()

    def start(names):
        tensors = {
            name: torch.empty(
                header[name]["shape"], dtype=_DTYPES[header[name]["dtype"]], device=device
            )
            for name in names
        }
        # This memory may still be in use, by kernels started before it was freed.
        ready = torch.cuda.current_stream(device).record_event()
        copies = []
        for name, tensor in tensors.items():
            data = tensor.view(-1).view(torch.uint8)
            offset = begin + header[name]["data_offsets"][0]
            for at in range(0, len(data), _PIECE):
                copies.append(pool.submit(copy, data[at : at + _PIECE], offset + at, ready))
        return tensors, copies

    with ThreadPoolExecutor(_THREADS) as pool:
        waiting, groups = deque(), iter(groups)
        try:
            while True:
                waiting.extend(start(names) for names in islice(groups, 3 - len(waiting)))
                if not waiting:
                    return
                tensors, copies = waiting.popleft()
                for done in copies:
                    done.result()
                yield tensors
                del tensors
        finally:
            pool.shutdown(cancel_futures=True)


def load_model(
    model_dir: str | Path,
    *,
    device="cuda:0",
    streamer=None,
    int8_linear=False,
    int8_attention=False,
    int8_lq_proj=False,
    lq_scale=None,
) -> WanTransformer3DModel:
    """Load one complete checkpoint strictly; no adapter merging or key rewriting.

    The transformer blocks that are in ``streamer``, a BlockStreamer, are given to it.
    ``int8_linear`` quantizes the blocks' linear layers, ``int8_attention`` prepares them
    for INT8 attention, and ``int8_lq_proj`` quantizes the projection of the LQ frames,
    which is faster when it knows how many times they are enlarged: ``lq_scale`` (height,
    width).

    The package has one prompt, for all videos: ``conditioning`` and each block's keys and
    values of it are computed here, and the layers that only did this are dropped (1.1 GiB).
    """
    root = Path(model_dir)
    path = root / "transformer.safetensors"
    names = validate_package(root)
    config = json.loads((root / "model_config.json").read_text())
    model = make_model(config, meta=True).eval()
    wrong = sorted(model.state_dict().keys() ^ set(names))
    if wrong:
        raise ValueError(f"{path} does not fit the model: {', '.join(wrong[:5])}")
    blocks = [[] for _ in model.blocks]
    others = [name for name in names if not name.startswith("blocks.")]
    for name in names:
        if name.startswith("blocks."):
            blocks[int(name.split(".")[1])].append(name)
    read = read_tensors(path, [others, *blocks], device)
    model.load_state_dict(next(read), strict=False, assign=True)
    prompt = load_file(root / "prompt.safetensors")["positive"]
    model.conditioning = model._cache_streaming_conditioning(
        torch.tensor([INFERENCE_TIMESTEP], device=device),
        prompt.to(device=device, dtype=torch.bfloat16),
    )
    for index, tensors in enumerate(read):
        block = model.blocks[index]
        block.load_state_dict(
            {name.split(".", 2)[2]: tensor for name, tensor in tensors.items()}, assign=True
        )
        del tensors
        cross = block.attn2
        key, value = cross.precompute_cross_attention_kv(model.conditioning.encoder_hidden_states)
        for name in _ONLY_PROMPT:
            delattr(cross, name.removeprefix("attn2."))
        if int8_attention:
            cross.prompt = PromptKV(key, value, cross)
        else:
            cross.register_buffer("prompt_key", key)
            cross.register_buffer("prompt_value", value)
        if int8_linear:
            quantize_block(block)
        if streamer is not None and index in streamer:
            streamer.add(index, block)
    if int8_lq_proj:
        model.lq_proj = Int8LQProj(model.lq_proj, lq_scale)
    torch.cuda.empty_cache()
    return model.requires_grad_(False)
