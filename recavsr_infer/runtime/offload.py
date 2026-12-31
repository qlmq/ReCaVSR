# Added in this fork (2026-12-21). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE). The approach is adapted from the RelayVSR
# fork's refvsr_inference/runtime/offload.py (Apache License 2.0).
"""Stream transformer blocks' weights from page-locked CPU memory.

The 30 blocks hold 8.1 GiB of BF16 weights (half of that in INT8). Where they do not all fit beside
the KV caches and the working memory, some of them stay in CPU memory: each is
copied to one of two GPU slots before it runs, on a separate CUDA stream while
the blocks before it compute. The same weights run, so the output is the same.

The blocks' KV caches (up to 6 latent frames each, 6.2 GiB in all at 4K) can go
the same way: a block's cache is copied in with its weights, and the planes it
keeps from the new frames are copied out after it.
"""

from __future__ import annotations

import ctypes
import math
import os
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import torch

from .cache import ACTIONS

GIB = 2**30
_ALIGN = 256  # bytes; each tensor in a packed block starts at a multiple


def spread(count, blocks):
    """``count`` block indices spread evenly, so that the blocks between two
    streamed ones hide the copy."""
    return [i * blocks // count for i in range(count)]


class PinnedArena:
    """Page-locked CPU memory handed out in pieces of 1 GiB chunks.

    PyTorch rounds every page-locked allocation up to a power of two, which would
    add 60% to the blocks' 0.3 GiB each; packed into chunks they waste under 10%.
    The memory lives as long as the tensors made from it.
    """

    CHUNK = GIB

    def __init__(self):
        self.chunks = []  # [uint8 tensor, bytes used]

    def allocate(self, size):
        size = -(-size // _ALIGN) * _ALIGN
        for chunk in self.chunks:
            if chunk[0].numel() - chunk[1] >= size:
                break
        else:
            data = torch.empty(
                max(size, self.CHUNK), dtype=torch.uint8, pin_memory=True
            )
            chunk = [data, 0]
            self.chunks.append(chunk)
        start = chunk[1]
        chunk[1] += size
        return chunk[0][start : start + size]

    def tensor(self, shape, dtype):
        size = math.prod(shape) * dtype.itemsize
        return self.allocate(size)[:size].view(dtype).view(shape)


class BlockStreamer:
    """Holds the weights of the ``streamed`` blocks (indices) in page-locked CPU
    memory. ``add`` each of them once; then call ``enter(i)`` before and
    ``leave(i)`` after every block that ``in`` this object, always in the same
    cyclic order.

    Each block is packed into one page-locked buffer, so a load is a single
    copy; while it is not loaded, its tensors point at that buffer.
    """

    def __init__(self, streamed, device):
        self.device = torch.device(device)
        self.order = sorted(streamed)
        self.arena = PinnedArena()
        self.layouts, self.host = {}, {}
        self.slots = None  # on the GPU, once every block is here
        self.copy_stream = torch.cuda.Stream(self.device)
        self.slot_free = [torch.cuda.Event() for _ in range(2)]
        for event in self.slot_free:
            event.record(torch.cuda.current_stream(self.device))
        self.loaded = {}  # block index -> (slot, copy-done event)
        self.last_slot = 1
        self.next = dict(zip(self.order, self.order[1:] + self.order[:1]))
        self.caches = {}
        self.kv_slots = None  # two GPU (K, V) pairs, from the second step on

    def __contains__(self, index):
        return index in self.order

    def add(self, index, block):
        """Take over the tensors of a block, which have their final dtypes."""
        layout, offset = [], 0
        for tensor in (*block.parameters(), *block.buffers()):
            size = tensor.numel() * tensor.element_size()
            layout.append((tensor, offset, size, tensor.dtype, tensor.shape))
            offset += -(-size // _ALIGN) * _ALIGN
        flat = self.arena.allocate(offset)
        for tensor, start, size, _, _ in layout:
            source = tensor.data.contiguous().reshape(-1).view(torch.uint8)
            flat[start : start + size].copy_(source)
        self.layouts[index], self.host[index] = layout, flat
        self._point(index, flat)
        if len(self.host) == len(self.order):
            size = max(flat.numel() for flat in self.host.values())
            self.slots = [
                torch.empty(size, dtype=torch.uint8, device=self.device) for _ in range(2)
            ]

    def stream_caches(self, caches):
        """Keep the blocks' FixedKVCache storage in CPU memory too. All blocks
        must be streamed: a block's slot is then always reloaded, with its
        updated cache, before the block runs again."""
        if len(self.order) < max(3, len(caches)):
            raise ValueError("KV caches are streamed only with all blocks' weights.")
        self.caches = dict(enumerate(caches))
        copies = deque()
        for cache in caches:
            cache.copy_stream = self.copy_stream
            cache.copies = copies
            cache.arena = self.arena

    def _load_cache(self, cache, slot):
        if self.kv_slots is None:
            tokens = max(c.key.shape[1] for c in self.caches.values() if c.capacity)
            self.kv_slots = [
                [
                    torch.empty(
                        (source.shape[0], tokens, *source.shape[2:]),
                        dtype=source.dtype,
                        device=self.device,
                    )
                    for source in (cache.key, cache.value)
                ]
                for _ in range(2)
            ]
        cache.loaded = []
        for source, target in zip((cache.key, cache.value), self.kv_slots[slot]):
            target = target[:, : source.shape[1]]
            target.copy_(source, non_blocking=True)
            cache.loaded.append(target)

    def _point(self, index, storage):
        for tensor, offset, size, dtype, shape in self.layouts[index]:
            tensor.data = storage[offset : offset + size].view(dtype).view(shape)

    def _load(self, index, slot):
        for other, (other_slot, _) in list(self.loaded.items()):
            if other_slot == slot:
                self._point(other, self.host[other])
                del self.loaded[other]
        host = self.host[index]
        target = self.slots[slot][: host.numel()]
        done = torch.cuda.Event()
        with torch.cuda.stream(self.copy_stream):
            # Do not overwrite the slot before its previous block has run.
            self.copy_stream.wait_event(self.slot_free[slot])
            target.copy_(host, non_blocking=True)
            cache = self.caches.get(index)
            if cache is not None and cache.key is not None:
                self._load_cache(cache, slot)
            done.record(self.copy_stream)
        self._point(index, target)
        self.loaded[index] = (slot, done)

    def enter(self, index):
        if index not in self.loaded:
            self._load(index, 1 - self.last_slot)
        slot, done = self.loaded[index]
        self.last_slot = slot
        torch.cuda.current_stream(self.device).wait_event(done)
        following = self.next[index]
        if following not in self.loaded:
            self._load(following, 1 - slot)  # copied while this block runs

    def leave(self, index):
        slot, _ = self.loaded[index]
        self.slot_free[slot].record(torch.cuda.current_stream(self.device))


# PyTorch allocations with all 30 blocks and their KV caches streamed, measured with
# the default decoder: 2.5 GiB at 720p (920 tokens per latent frame), 3.3 at 1080p
# (2,040) and 8.7 at 4K (8,160), the KV caches' GPU slots included.
STREAMED_BASE = 1.8 * GIB
STREAMED_PER_TOKEN = 8.5e-4 * GIB
# With the DiT, the LQ projection and the decoder in INT8: 1.15, 1.64 and 4.31 GiB.
STREAMED_BASE_INT8 = 0.75 * GIB
STREAMED_PER_TOKEN_INT8 = 4.4e-4 * GIB
KV_BYTES_PER_TOKEN = 2 * 3072 * 2  # BF16 keys and values
KV_BYTES_PER_TOKEN_INT8 = 2 * 3072 + 24  # INT8, with four floats per 16 tokens and head
# Less than this free on the GPU: do not keep cached memory from block to block.
LOW_MEMORY = 1.5 * GIB
# Kept free besides the estimate: what the allocator reserves without using, compiled
# kernels, other programs growing a little. Generous, because streaming more blocks
# costs no measurable time, Windows pages GPU memory out when it runs short, and giving
# back cached memory (trim_cached_memory) stops the GPU for 20 ms each time.
MARGIN = LOW_MEMORY + 0.5 * GIB
MARGIN_OF_WORKING = 0.5


def nvenc_bytes(height, width):
    """GPU memory of an NVENC session at this output size, with lookahead."""
    return int((0.25 + 0.25 * height * width / 1e6) * GIB)


@lru_cache(maxsize=None)
def _nvml(index):
    """The driver's management library and its handle of a CUDA device, or None."""
    try:
        name = "nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1"
        library, handle = ctypes.CDLL(name), ctypes.c_void_p()
        uuid = str(torch.cuda.get_device_properties(index).uuid)
        uuid = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
        if library.nvmlInit_v2() or library.nvmlDeviceGetHandleByUUID(
            uuid.encode(), ctypes.byref(handle)
        ):
            return None
        return library, handle
    except (AttributeError, OSError):
        return None


def free_gpu_memory(device):
    """GPU memory that no program uses, in bytes. On Windows CUDA's own number leaves out
    what other programs use: it is what this one may have by paging theirs out."""
    free = torch.cuda.mem_get_info(device)[0]
    nvml = _nvml(torch.device(device).index or 0)
    if nvml is not None:
        library, handle = nvml
        memory = (ctypes.c_ulonglong * 3)()  # total, free, used
        if not library.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)):
            free = min(free, memory[1])
    return free


def trim_cached_memory(device, always=False):
    """Give back GPU memory that PyTorch only caches when little is left free.

    Windows lets GPU memory be overcommitted and pages it between programs. With the
    GPU full, a 4K run stood still as soon as another program used the GPU at all.
    """
    if always or free_gpu_memory(device) < LOW_MEMORY:
        torch.cuda.empty_cache()


def available_memory():
    """(bytes of CPU memory free, bytes that can still be committed); None if unknown.

    Windows refuses allocations beyond RAM + page file ("commit"), and counts GPU
    memory in it, so a run can fail there with RAM to spare.
    """
    if os.name == "nt":

        class Status(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                ("total", ctypes.c_ulonglong),
                ("available", ctypes.c_ulonglong),
                ("total_commit", ctypes.c_ulonglong),
                ("available_commit", ctypes.c_ulonglong),
                ("others", ctypes.c_ulonglong * 3),
            ]

        status = Status(length=ctypes.sizeof(Status))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.available, status.available_commit
        return None, None
    try:
        with open("/proc/meminfo", encoding="ascii") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024, None
    except (OSError, ValueError):
        pass
    return None, None


@dataclass(frozen=True)
class OffloadPlan:
    blocks: int  # DiT blocks with their weights in CPU memory
    kv: bool  # their KV caches too
    peak: int  # estimated PyTorch allocations, bytes
    free: int  # GPU memory free before loading, bytes
    pinned: int  # page-locked CPU memory, bytes

    def check_cpu_memory(self, reserve=0, encoder=0):
        """MemoryError if the plan cannot fit, with ``reserve`` GPU memory for NVENC or
        ``encoder`` CPU memory for an encoder there (it touches about 2/3 of it)."""
        ram, commit = available_memory()
        pinned = 1.1 * self.pinned
        needed = pinned + 2 * GIB + 2 * encoder / 3
        if (self.pinned or encoder) and ram is not None and needed > ram:
            what = " and ".join(
                name
                for name, size in (
                    ("keeping part of the DiT in CPU memory", self.pinned),
                    ("the video encoder", encoder),
                )
                if size
            )
            raise MemoryError(
                f"This run needs {needed / GIB:.1f} GiB of RAM for {what}; "
                f"{ram / GIB:.1f} GiB is available."
            )
        # The GPU memory counts, with what PyTorch's allocator keeps unused (up to 40%),
        # and so do Python, the frames and compiling.
        needed = pinned + min(1.4 * self.peak, self.free) + reserve + encoder + 8 * GIB
        if commit is not None and needed > commit:
            video = f", {encoder / GIB:.0f} GiB for the video encoder" if encoder else ""
            raise MemoryError(
                f"This run needs about {needed / GIB:.0f} GiB of virtual memory (RAM and "
                f"page file, GPU memory included{video}); {commit / GIB:.1f} GiB is "
                "available. Close other programs or enlarge the page file."
            )

    def describe(self):
        if not self.blocks:
            where = "DiT fully in GPU memory"
        else:
            kv = " and all KV caches" if self.kv else ""
            where = (
                f"weights of {self.blocks}/30 DiT blocks{kv} in CPU memory "
                f"({self.pinned / GIB:.1f} GiB page-locked)"
            )
        return (
            f"{where}; estimated GPU use {self.peak / GIB:.1f} GiB of "
            f"{self.free / GIB:.1f} GiB free"
        )


def plan_offload(
    *,
    height,
    width,
    block_bytes,
    actions,
    free,
    limit=None,
    reserve=0,
    blocks=None,
    kv=None,
    int8=False,
    int8_attention=False,
):
    """The least streaming that fits comfortably, or else as much as possible.

    ``height`` and ``width`` are the padded output's; ``actions`` the KV router's
    action per block; ``reserve`` GPU memory something else will take (NVENC).
    ``free`` is what other programs leave, ``limit`` (default: the same) what this one can
    get at most. ``blocks`` / ``kv`` fix a choice. ``int8``: the DiT, the LQ projection and
    the decoder all run in INT8. MemoryError if even full streaming cannot fit.
    """
    total = len(actions)
    tokens = (height // 32) * (width // 32)
    plane = tokens * (KV_BYTES_PER_TOKEN_INT8 if int8_attention else KV_BYTES_PER_TOKEN)
    capacities = [ACTIONS[a][0] + 2 * ACTIONS[a][1] for a in actions]
    base = STREAMED_BASE_INT8 if int8 else STREAMED_BASE
    working = (STREAMED_PER_TOKEN_INT8 if int8 else STREAMED_PER_TOKEN) * tokens

    def plan(count, stream_kv):
        peak = base + working + (total - count) * block_bytes
        if not count:
            peak -= 2 * block_bytes  # no slots
        if not stream_kv:
            peak += (sum(capacities) - 2 * max(capacities)) * plane
        pinned = count * block_bytes + (sum(capacities) * plane if stream_kv else 0)
        return OffloadPlan(count, stream_kv, int(peak), free, int(pinned))

    if kv and blocks not in (None, total):
        raise ValueError(f"--dit-offload-kv on needs --dit-offload-blocks {total}.")
    choices = [
        plan(count, stream_kv)
        for stream_kv in (False, True)
        for count in range(total + 1)
        if (count == total or not stream_kv)
        and (blocks is None or count == blocks)
        and (kv is None or stream_kv == kv)
    ]
    budget = free - reserve - MARGIN - MARGIN_OF_WORKING * working
    for choice in choices:
        if choice.peak <= budget:
            return choice
    choice = choices[-1]
    limit = free if limit is None else limit
    if blocks is None and choice.peak > limit:
        raise MemoryError(
            f"A {width}x{height} output needs about {choice.peak / GIB:.1f} GiB of GPU "
            f"memory even with the DiT in CPU memory; {limit / GIB:.1f} GiB is free."
        )
    return choice
