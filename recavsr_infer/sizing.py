# Added in this fork (2026-12-22): moved from video.py, so that the script checks its
# arguments without importing PyTorch. Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE).
"""The output size."""

from __future__ import annotations

import math
from fractions import Fraction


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
