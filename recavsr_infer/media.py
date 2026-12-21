# Added in this fork (2026-12-21). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE). FrameCount, prefetch and VideoWriter are
# adapted from the RelayVSR fork's refvsr_inference/media.py (Apache License 2.0).
"""Incremental video input and output: no more than a few blocks are in memory.

Input frames are decoded (and enlarged) ahead on one background thread; output
frames are converted, encoded and muxed on another.
"""

from __future__ import annotations

import os
import queue
import re
import tempfile
import threading
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import cv2
import torch

from .color import RGBDecoder, YUVEncoderInput
from .encoding import CONTAINER_FORMATS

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


def publish(temporary, destination):
    """Move a finished file into place; FileExistsError if something is there."""
    if os.name != "nt":  # Windows' rename already refuses to overwrite
        try:
            os.link(temporary, destination)
        except FileExistsError:
            raise
        except OSError:  # no hard links on this file system
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"Output exists: {destination}") from None
        else:
            temporary.unlink()
            return
    os.rename(temporary, destination)


class VideoWriter:
    """Writes RGB frames to a temporary file next to ``path``; ``finish``
    completes it and moves it into place. Leaving the ``with`` block without
    ``finish`` (an error, a cancel) removes the temporary file.

    Color conversion, encoding and muxing run on a background thread, so the
    encoder works while the model computes the next block. ``write`` hands
    frames over through a queue about one block long and raises the thread's
    error, if it had one. Every wait has a short timeout, so Ctrl+C (and
    "cancel") interrupts it on Windows too. The thread also writes what the encoder still
    holds at the end: SVT-AV1 is busy with that for tens of seconds at 4K, up to 10 s of it
    in one call. An error or a cancel does not wait for such a call to return.

    A frame is copied into a reused page-locked buffer on a separate
    stream, without waiting for the GPU: the thread waits for the copy, so the
    caller can queue the next frame's work while this one finishes.
    """

    QUEUE_FRAMES = 8
    STOP_SECONDS = 1  # how long to wait for the thread after an error or a cancel

    def __init__(self, path, rate, encoder):
        self.path, self.rate, self.encoder = Path(path), Fraction(rate), encoder
        self.container = self.stream = self.temporary = None
        self.to_yuv = YUVEncoderInput(encoder.encoder_pixel_format)
        self.frames = 0  # frames handed to write()
        self.encoded = 0  # frames the thread has encoded
        self.error = None
        self.queue = queue.Queue(maxsize=self.QUEUE_FRAMES)
        self.stop = threading.Event()
        self.container_lock = threading.Lock()  # the thread uses it, __exit__ closes it
        self.thread = None
        self.copy_stream = None
        self.buffers = None  # free page-locked buffers

    def __enter__(self):
        suffix = self.path.suffix.lower()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            prefix=".recavsr-", suffix=suffix, dir=self.path.parent, delete=False
        )
        self.temporary = Path(handle.name)
        handle.close()
        try:
            self.container = av.open(
                str(self.temporary), mode="w", format=CONTAINER_FORMATS[suffix]
            )
        except BaseException:
            self.temporary.unlink(missing_ok=True)
            raise
        self.thread = threading.Thread(
            target=self._run, name="video-writer", daemon=True
        )
        self.thread.start()
        return self

    def write(self, frame):
        """Queue a CUDA tensor of RGB [H,W,3]: uint8, or uint16 for 10-bit output."""
        self._put(self._copy_from_gpu(frame))
        self.frames += 1

    def _put(self, item):
        while True:
            self._raise_error()
            try:
                self.queue.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def _copy_from_gpu(self, frame):
        """Start copying ``frame`` to a free page-locked buffer; return
        (buffer, copy-done event) without waiting for the copy."""
        if self.buffers is None:
            self.copy_stream = torch.cuda.Stream(frame.device)
            # The queue's frames, the one being encoded, and the one being copied.
            self.buffers = queue.Queue()
            for _ in range(self.QUEUE_FRAMES + 2):
                self.buffers.put(
                    torch.empty(frame.shape, dtype=frame.dtype, pin_memory=True)
                )
        while True:
            self._raise_error()
            try:
                buffer = self.buffers.get(timeout=0.1)
                break
            except queue.Empty:
                continue
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(frame.device))
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(ready)
            buffer.copy_(frame, non_blocking=True)
            copied = torch.cuda.Event()
            copied.record(self.copy_stream)
        # Keep the GPU memory from being reused before the copy has read it.
        frame.record_stream(self.copy_stream)
        return buffer, copied

    def _raise_error(self):
        if self.error is not None:
            raise RuntimeError(f"Encoding failed: {self.error}") from self.error

    def _run(self):
        try:
            while not self.stop.is_set():
                try:
                    item = self.queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    if self.stream is not None:
                        self._mux(self.stream.encode_lazy(None))
                    return
                buffer, copied = item
                copied.synchronize()
                self._encode(buffer.numpy())
                self.buffers.put(buffer)
        except BaseException as error:  # reported by write() / finish()
            self.error = error

    def _encode(self, rgb):
        height, width = rgb.shape[:2]
        if self.stream is None:
            with self.container_lock:
                if self.stop.is_set():
                    return
                stream = self.container.add_stream(self.encoder.codec, rate=self.rate)
            self.encoder.configure(stream.codec_context, width, height)
            if self.encoder.hevc and self.path.suffix.lower() in (".mp4", ".mov"):
                stream.codec_context.codec_tag = "hvc1"  # for Apple players
            self.stream = stream
        yuv = self.to_yuv(rgb)
        # The filter graph's frames carry its 1/1000 time base: number them in
        # the encoder's, 1/fps (add_stream's rate), instead.
        yuv.time_base = 1 / self.rate
        yuv.pts = self.encoded
        self._mux(self.stream.encode(yuv))
        self.encoded += 1

    def _mux(self, packets):
        for packet in packets:
            with self.container_lock:
                if self.stop.is_set():
                    return
                self.container.mux(packet)

    def _join(self):
        while self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=0.1)

    def finish(self):
        """Encode what is queued and move the finished video into place."""
        self._put(None)
        self._join()
        self._raise_error()
        if self.stream is None:
            raise ValueError("Cannot write an empty video.")
        container, self.container = self.container, None
        container.close()
        publish(self.temporary, self.path)

    def __exit__(self, exc_type, exc, traceback):
        # After an error or a cancel the thread stops after its current frame, but it may
        # be in a long call of the encoder. Once stop is set it leaves the container alone.
        self.stop.set()
        self.thread.join(timeout=self.STOP_SECONDS)
        try:
            with self.container_lock:
                if self.container is not None:
                    self.container.close()
        except Exception:
            if exc_type is None:
                raise
        finally:
            self.temporary.unlink(missing_ok=True)
