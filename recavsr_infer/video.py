# Modified in this fork (2026-12-21): blocks are assembled from a stream of frames and
# moved to the GPU piece by piece; reading and writing videos moved to media.py; an
# output size can come from its height.
"""Output size and blockwise model input."""

from __future__ import annotations

import math
from fractions import Fraction

import cv2
import torch
import torch.nn.functional as F

from .runtime.constants import BODY_RGB_FRAMES, PREFIX_RGB_FRAMES, SPATIAL_TOKEN_STRIDE


def validate_scale(scale):
    """Return a finite positive spatial scale (time is never resampled)."""
    if isinstance(scale, bool):
        raise ValueError("Scale must be a finite positive number.")
    try:
        scale = float(scale)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Scale must be a finite positive number.") from error
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Scale must be a finite positive number.")
    return scale


def scaled_size(height, width, scale=4.0):
    """Round each scaled dimension half-up, shared by preparation and cropping."""
    scale = validate_scale(scale)
    if height < 1 or width < 1:
        raise ValueError("Input dimensions must be positive.")
    dimensions = (height * scale, width * scale)
    if any(not math.isfinite(x) or x > 2**31 - 1 for x in dimensions):
        raise ValueError("Scaled dimensions exceed the supported integer range.")
    result = tuple(math.floor(x + 0.5) for x in dimensions)
    if min(result) < 1:
        raise ValueError("Scale produces an empty output dimension.")
    return result


def size_for_height(info, height):
    """(height, width) with the input's display aspect ratio in square pixels; the
    width is even."""
    width = Fraction(height * info.width, info.height) * info.pixel_aspect
    return height, max(2, 2 * math.floor(width / 2 + Fraction(1, 2)))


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


def quantize_rgb(rgb: torch.Tensor, white: int, dtype: torch.dtype) -> torch.Tensor:
    """[3,H,W] values in [-1,1] -> integer RGB [H,W,3] with 1.0 at ``white``."""
    x = rgb.permute(1, 2, 0).float().clamp(-1, 1)
    return ((x + 1) * (white / 2)).round().to(dtype).contiguous()
