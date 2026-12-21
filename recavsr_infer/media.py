# Added in this fork (2026-12-21). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE). FrameCount and prefetch are adapted from the
# RelayVSR fork's refvsr_inference/media.py (Apache License 2.0). 2026-12-22: the
# output (VideoWriter) moved to writer.py.
"""Incremental video input: no more than a few blocks are in memory.

Input frames are decoded (and enlarged) ahead on a background thread.
"""

from __future__ import annotations

import queue
import re
import threading
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import cv2

from .color import RGBDecoder

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
DEFAULT_IMAGE_FPS = 25


def _video_stream(container, path):
    if not container.streams.video:
        raise ValueError(f"Input contains no video stream: {path}")
    return container.streams.video[0]


def _image_paths(path):
    # Numeric frame order works for both 1.png/2.png/10.png and zero-padded names.
    names = sorted(
        (
            p
            for p in path.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=lambda p: (
            tuple(
                int(part) if part.isdigit() else part.lower()
                for part in re.split(r"(\d+)", p.name)
            ),
            p.name,
        ),
    )
    if not names:
        raise ValueError(f"No images in {path}.")
    return names


def _read_image(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Unreadable image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@dataclass(frozen=True)
class InputInfo:
    height: int
    width: int
    rate: Fraction
    pixel_aspect: Fraction = Fraction(1)  # a pixel's width / height


def probe_input(path, fps=None) -> InputInfo:
    """Size and frame rate; ``fps`` changes playback, not sampling."""
    path = Path(path)
    aspect = None
    if path.is_dir():
        height, width = _read_image(_image_paths(path)[0]).shape[:2]
        rate = Fraction(str(fps or DEFAULT_IMAGE_FPS))
    else:
        with av.open(str(path)) as container:
            stream = _video_stream(container, path)
            height, width = stream.codec_context.height, stream.codec_context.width
            rate = Fraction(str(fps)) if fps else stream.average_rate
            aspect = stream.sample_aspect_ratio
        if rate is None:
            raise ValueError("Input has no average frame rate; provide --fps.")
    if min(height, width) < 1 or rate <= 0:
        raise ValueError("Input must have a frame size and a positive frame rate.")
    return InputInfo(height, width, Fraction(rate), Fraction(aspect or 1))


class FrameCount:
    """Number of frames in an input, for progress reports.

    Exact at once for image directories and for containers that store it (mp4,
    mov). Other videos (mkv, ...) are counted on a background thread by reading
    their packets without decoding them; until that finishes the count is
    estimated from duration x frame rate. Failures leave the count unknown.
    """

    def __init__(self, path):
        path = Path(path)
        self.exact = self.estimate = None
        try:
            if path.is_dir():
                self.exact = len(_image_paths(path))
                return
            with av.open(str(path)) as container:
                stream = _video_stream(container, path)
                if stream.frames > 0:
                    self.exact = int(stream.frames)
                    return
                rate = stream.average_rate or stream.guessed_rate
                if stream.duration is not None and stream.time_base is not None:
                    seconds = float(stream.duration * stream.time_base)
                elif container.duration is not None:
                    seconds = container.duration / av.time_base
                else:
                    seconds = None
                if rate and seconds:
                    self.estimate = max(1, round(seconds * float(rate)))
        except Exception:
            return
        threading.Thread(
            target=self._count_packets, args=(path,), name="frame-count", daemon=True
        ).start()

    def _count_packets(self, path):
        try:
            with av.open(str(path)) as container:
                stream = _video_stream(container, path)
                count = sum(1 for packet in container.demux(stream) if packet.size)
        except Exception:
            return
        if count:
            self.exact = count

    def total(self, limit=None, produced=0):
        """(frames to expect with this limit, exact?); (None, False) if unknown."""
        exact = self.exact is not None
        count = self.exact if exact else self.estimate
        if limit is not None and (count is None or count > limit):
            return limit, exact
        if count is not None and count < produced:
            return produced, False
        return count, exact


def read_frames(path, *, size, limit=None):
    """Yield RGB uint8 [H,W,3] arrays, all of ``size`` (height, width)."""
    path = Path(path)
    if limit is not None and limit < 1:
        raise ValueError("Frame limit must be positive.")

    def images():
        for name in _image_paths(path):
            yield _read_image(name)

    def video():
        with av.open(str(path)) as container:
            to_rgb = RGBDecoder()
            for frame in container.decode(_video_stream(container, path)):
                yield to_rgb(frame)

    source = images() if path.is_dir() else video()
    count = 0
    try:
        for rgb in source:
            if rgb.shape[:2] != tuple(size):
                raise ValueError(
                    f"Input frames must be equally sized: frame {count + 1} is "
                    f"{rgb.shape[1]}x{rgb.shape[0]}, not {size[1]}x{size[0]}."
                )
            yield rgb
            count += 1
            if count == limit:
                break
    finally:
        source.close()
    if not count:
        raise ValueError("No frames were decoded from the input.")


def prefetch(iterator, depth):
    """Run ``iterator`` on a background thread, up to ``depth`` items ahead.
    Its errors are raised here; closing this generator stops the thread.
    Waits have a short timeout so that Ctrl+C interrupts them on Windows."""
    items = queue.Queue(maxsize=depth)
    stop = threading.Event()
    end = object()
    failure = []

    def put(item):
        while not stop.is_set():
            try:
                items.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def run():
        try:
            for item in iterator:
                put(item)
                if stop.is_set():
                    break
        except BaseException as error:  # raised by the consumer
            failure.append(error)
        finally:
            iterator.close()
        put(end)

    thread = threading.Thread(target=run, name="video-reader", daemon=True)
    thread.start()
    try:
        while True:
            try:
                item = items.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is end:
                if failure:
                    raise failure[0]
                return
            yield item
    finally:
        stop.set()
        while thread.is_alive():
            thread.join(timeout=0.1)
