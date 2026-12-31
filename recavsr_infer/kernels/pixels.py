# Added in this fork (2027-01-01). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE).
"""Frames in integers <-> the tokens of INT8 inference, 16x16 pixels each, color by color
(pixels.cu): the order of ``F.pixel_unshuffle``."""

from __future__ import annotations

from functools import lru_cache

import torch

from ..color import RGB48_WHITE
from .nvrtc import LATER, Kernels, stream

PATCH = 16  # pixels, both ways, of a token
VALUES = 3 * PATCH * PATCH


@lru_cache(maxsize=1)
def _kernels():
    return Kernels(("common.cu", "pixels.cu"))


@lru_cache(maxsize=16)
def _launch(name, tokens, *arguments):
    blocks = min(tokens, 8 * torch.cuda.get_device_properties(None).multi_processor_count)
    return _kernels().bind(name, (blocks,), PATCH * PATCH, (LATER, LATER, *arguments))


def to_tokens(frame, rows, columns, *, half):
    """A frame [height, width, 3] in uint8 as [rows * columns, VALUES], value - 128 in INT8 or
    ``half`` in FP16. Beyond its edge come the pixels before it, mirrored, or where those are
    too few the edge itself."""
    dtype = torch.float16 if half else torch.int8
    result = torch.empty((rows * columns, VALUES), dtype=dtype, device=frame.device)
    launch = _launch("tokens", rows * columns, rows, columns, *frame.shape[:2], int(half))
    launch(stream(), frame, result)
    return result


def to_frames(tokens, rows, columns, height, width, deep=False):
    """[frames * rows * columns, VALUES] in FP16, -1 to 1, as frames [frames, height, width,
    3], cropped: uint8, or ``deep`` uint16 with white at RGB48_WHITE."""
    tokens = tokens.reshape(-1, VALUES)
    count = tokens.shape[0] // (rows * columns)
    white, dtype = (RGB48_WHITE, torch.uint16) if deep else (255, torch.uint8)
    result = torch.empty((count, height, width, 3), dtype=dtype, device=tokens.device)
    launch = _launch(
        "frames", tokens.shape[0], count, rows, columns, height, width, float(white), int(deep)
    )
    launch(stream(), tokens, result)
    return result
