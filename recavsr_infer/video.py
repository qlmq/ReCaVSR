# Modified in this fork (2026-12-21): blocks are assembled from a stream of frames and
# moved to the GPU piece by piece; reading and writing videos moved to media.py; an
# output size can come from its height. 2026-12-22: the output size moved to sizing.py.
# 2026-12-24: LQBlock.tokens, the frames in INT8 for int8_conv.py.
"""Blockwise model input."""

from __future__ import annotations

import cv2
import torch
import torch.nn.functional as F

from .runtime.constants import BODY_RGB_FRAMES, PREFIX_RGB_FRAMES, SPATIAL_TOKEN_STRIDE


def enlarge_frames(frames, height, width, *, keep_input=False):
    """Yield (page-locked uint8 [height,width,3] tensor, input frame or None)."""
    for frame in frames:
        enlarged = torch.empty((height, width, 3), dtype=torch.uint8, pin_memory=True)
        cv2.resize(
            frame,
            (width, height),
            dst=enlarged.numpy(),
            interpolation=cv2.INTER_LINEAR,
        )
        yield enlarged, frame if keep_input else None


def assemble_blocks(items):
    """Group a video's frames into its blocks; yield (items, block length).

    The first block is longer; the last one may hold fewer items than its length.
    """
    block, length = [], PREFIX_RGB_FRAMES
    for item in items:
        block.append(item)
        if len(block) == length:
            yield block, length
            block, length = [], BODY_RGB_FRAMES
    if block:
        yield block, length


class LQBlock:
    """One block of enlarged input frames, as the model's normalized input.

    The frames stay uint8 in page-locked CPU memory; ``tensor`` normalizes and
    pads any range of them on the GPU when it is needed (at 4K the whole first
    block in FP32 would hold 2 GiB while the transformer runs). A block that is
    not full repeats its last frame; only valid frames are written out.
    """

    def __init__(self, frames, length, *, device):
        if not 1 <= len(frames) <= length:
            raise ValueError("Invalid temporal block.")
        self.frames, self.length, self.device = frames, length, device
        self.size = tuple(frames[0].shape[:2])
        height, width = self.size
        self.padding = (
            (-width) % SPATIAL_TOKEN_STRIDE,
            (-height) % SPATIAL_TOKEN_STRIDE,
        )
        self.shape = (1, 3, length, height + self.padding[1], width + self.padding[0])

    def tensor(self, dtype, start=0, stop=None):
        """Frames [start, stop) as [1,3,T,H,W] in [-1,1], padded to the token grid."""
        stop = self.length if stop is None else stop
        height, width = self.size
        pw, ph = self.padding
        result = torch.empty(
            (1, 3, stop - start, *self.shape[3:]), dtype=dtype, device=self.device
        )
        for index in range(start, stop):
            if index >= len(self.frames) and index > start:
                result[:, :, index - start] = result[:, :, index - start - 1]
                continue
            x = self.frames[min(index, len(self.frames) - 1)]
            x = x.to(self.device, non_blocking=True).permute(2, 0, 1).unsqueeze(0)
            x = x.to(torch.float32) / 127.5 - 1.0
            if pw:
                x = F.pad(x, (0, pw, 0, 0), mode="reflect" if pw < width else "replicate")
            if ph:
                x = F.pad(
                    x, (0, 0, 0, ph), mode="reflect" if ph < height else "replicate"
                )
            result[:, :, index - start] = x
        return result

    def tokens(self, patch):
        """The frames as INT8 [T * rows * columns, 3 * patch * patch], value - 128: a
        token per square of ``patch`` pixels, channel by channel, padded as ``tensor``."""
        pw, ph = self.padding
        height, width = self.shape[3:]
        result = torch.empty(
            (self.length, height // patch, width // patch, 3 * patch * patch),
            dtype=torch.int8, device=self.device,
        )  # fmt: skip
        for index in range(self.length):
            if index >= len(self.frames):
                result[index] = result[index - 1]
                continue
            x = self.frames[index].to(self.device, non_blocking=True).permute(2, 0, 1)
            for axis, amount in ((2, pw), (1, ph)):
                if amount:  # the pixels before the edge, mirrored, or the edge repeated
                    size = x.shape[axis]
                    place = torch.arange(size + amount, device=self.device)
                    mirrored = 2 * (size - 1) - place if amount < size else size - 1
                    x = x.index_select(axis, torch.where(place < size, place, mirrored))
            x = x.reshape(3, height // patch, patch, width // patch, patch)
            x = x.permute(1, 3, 0, 2, 4).flatten(2)
            result[index] = (x ^ 128).view(torch.int8)
        return result.flatten(0, 2)


def quantize_rgb(rgb: torch.Tensor, white: int, dtype: torch.dtype) -> torch.Tensor:
    """[3,H,W] values in [-1,1] -> integer RGB [H,W,3] with 1.0 at ``white``."""
    x = rgb.permute(1, 2, 0).float().clamp(-1, 1)
    return ((x + 1) * (white / 2)).round().to(dtype).contiguous()
