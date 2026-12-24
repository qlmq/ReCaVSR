# Modified in this fork (2026-12-21): the storage can be in page-locked CPU memory, copied
# to the GPU by BlockStreamer (offload.py), and values may be FP16 beside BF16 keys.
# 2026-12-24: keys and values may also differ in their last dimensions.
"""Fixed-storage KV retention; logical recent/anchor choices match ReCaVSR."""

from __future__ import annotations

from functools import lru_cache

import torch

from .constants import ROPE_WINDOW_LATENTS

ACTIONS = {
    "none": (0, False),
    "recent_1": (1, False),
    "recent_2": (2, False),
    "recent_4": (4, False),
    "anchor": (0, True),
    "recent_2_anchor": (2, True),
    "recent_4_anchor": (4, True),
}


@lru_cache(maxsize=256)
def _metadata(device: str, slots: tuple, positions: tuple):
    # Int32 is required by the Triton slot loop; -1 means an unused physical slot.
    return (
        torch.tensor(slots, dtype=torch.int32, device=device),
        torch.tensor(positions, dtype=torch.int32, device=device),
    )


def retained_frames(indices, action, *, initial=5, stride=6, anchors=2):
    """Select a chronological union of recent frames and periodic anchors."""
    recent, use_anchor = ACTIONS[action]
    keep = set(indices[-recent:]) if recent else set()
    if use_anchor:
        keep.update(
            [i for i in indices if i >= initial and (i - initial) % stride == 0][
                -anchors:
            ]
        )
    return tuple(i for i in indices if i in keep)


class FixedKVCache:
    """Bounded KV storage indexed by absolute latent frame, not RGB frame.

    Retention selects logical frame IDs; physical slots remain stable until reused.
    No past activations are recomputed when the rolling RoPE origin advances.
    """

    def __init__(self, action, *, initial=5, stride=6, anchors=2):
        if action not in ACTIONS or stride <= 0 or anchors <= 0:
            raise ValueError("Invalid static KV router.")
        self.action, self.initial, self.stride, self.anchors = (
            action,
            initial,
            stride,
            anchors,
        )
        recent, use_anchor = ACTIONS[action]
        self.capacity = recent + (anchors if use_anchor else 0)
        self.key = self.value = None
        self.frame_to_slot: dict[int, int] = {}
        self.next_latent_frame = 0
        self.signature = None
        # With a copy stream the storage is in CPU memory, and BlockStreamer sets
        # ``loaded`` to its copy on the GPU before each use.
        # ``copies`` holds the events of the last copies off the GPU, of all caches.
        self.copy_stream = self.arena = self.copies = None
        self.loaded = None

    def _allocate(self, like, shape):
        if self.copy_stream is None:
            return like.new_empty(shape)
        return self.arena.tensor(shape, like.dtype)

    def _store(self, planes):
        """Copy (destination, source) planes, off the GPU on the copy stream."""
        if self.copy_stream is None:
            for destination, source in planes:
                destination.copy_(source)
            return
        # The GPU memory of a copy's source is free again only when the copy is done,
        # and Python runs far ahead of the GPU: without a bound, dozens of blocks' K and
        # V piled up (6 GiB and more at 4K) until the GPU was full.
        while len(self.copies) > 1:
            self.copies.popleft().synchronize()
        self.copy_stream.wait_stream(torch.cuda.current_stream(self.copy_stream.device))
        with torch.cuda.stream(self.copy_stream):
            for destination, source in planes:
                destination.copy_(source, non_blocking=True)
                source.record_stream(self.copy_stream)
        self.copies.append(self.copy_stream.record_event())

    def history(self, current, *, origin, train_frames=ROPE_WINDOW_LATENTS):
        """Expose physical buffers, slot IDs and positions relative to the RoPE origin."""
        batch, _, *rest = current.shape
        if self.key is None or not self.frame_to_slot:
            empty = current.new_empty((batch, 0, *rest))
            slots, positions = _metadata(str(current.device), (), ())
            return empty, empty, slots, positions
        ids = tuple(sorted(self.frame_to_slot))
        mapped = tuple(i - origin for i in ids)
        if min(mapped) < 0 or max(mapped) >= train_frames:
            raise ValueError("Selected KV exceeds the rolling RoPE training interval.")
        slots = tuple(self.frame_to_slot[i] for i in ids) + (-1,) * (
            self.capacity - len(ids)
        )
        positions = mapped + (0,) * (self.capacity - len(ids))
        si, pi = _metadata(str(current.device), slots, positions)
        key, value = (
            (self.key, self.value) if self.copy_stream is None else self.loaded
        )
        return key, value, si, pi

    def commit(self, key, value, *, frames, start):
        """Copy only newly retained KV planes after a successful attention block."""
        if key.ndim < 3 or value.ndim < 3:
            raise ValueError("KV tensors must have shape [B,tokens or planes,...].")
        if key.device != value.device:
            raise ValueError("Key and value must share a device.")
        if start != self.next_latent_frame or frames <= 0 or key.shape[:2] != value.shape[:2]:
            raise ValueError("KV commits must be consecutive, shape-matched blocks.")
        if key.shape[1] % frames:
            raise ValueError("KV length must contain complete spatial planes.")
        span = key.shape[1] // frames
        dtypes = (key.dtype, value.dtype)
        shapes = (key.shape[0], span, key.shape[2:], value.shape[2:])
        signature = (*shapes, dtypes, key.device)
        if self.signature is not None and self.signature != signature:
            raise ValueError("KV geometry changed within a video; reset the state.")
        self.signature = signature
        current_ids = tuple(range(start, start + frames))
        candidates = tuple(sorted(self.frame_to_slot)) + current_ids
        selected = retained_frames(
            candidates,
            self.action,
            initial=self.initial,
            stride=self.stride,
            anchors=self.anchors,
        )
        self.next_latent_frame += frames
        if not self.capacity:
            return
        if self.key is None:
            tokens = (key.shape[0], self.capacity * span)
            self.key = self._allocate(key, (*tokens, *key.shape[2:]))
            self.value = self._allocate(value, (*tokens, *value.shape[2:]))
        self.frame_to_slot = {
            i: s for i, s in self.frame_to_slot.items() if i in selected
        }
        free = iter(
            sorted(set(range(self.capacity)) - set(self.frame_to_slot.values()))
        )
        planes = []
        for i in selected:
            if i in self.frame_to_slot:
                continue
            slot = next(free)
            offset = i - start
            if offset < 0:
                raise RuntimeError("Retention tried to resurrect an evicted KV frame.")
            stored = slice(slot * span, (slot + 1) * span)
            current = slice(offset * span, (offset + 1) * span)
            planes.append((self.key[:, stored], key[:, current]))
            planes.append((self.value[:, stored], value[:, current]))
            self.frame_to_slot[i] = slot
        self._store(planes)

    @property
    def frame_indices(self):
        return tuple(sorted(self.frame_to_slot))
