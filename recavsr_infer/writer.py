# Added in this fork (2026-12-22). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE). Adapted from the RelayVSR fork's
# refvsr_inference/writer.py (Apache License 2.0).
"""Video output: frames are encoded on a background thread into a temporary file next
to the output, which is moved into place only when the video is complete.

The same file in the RelayVSR, ReCaVSR and SwiftVR forks: change them together.
"""

from __future__ import annotations

import ctypes
import os
import queue
import tempfile
import threading
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import torch

from .color import YUVEncoderInput
from .encoding import CONTAINER_FORMATS


def publish(temporary, destination, overwrite=False):
    """Move a finished file into place; FileExistsError if something is there, unless
    ``overwrite``."""
    if overwrite:
        os.replace(temporary, destination)
        return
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
    """Writes RGB frames to a temporary file next to ``path``; ``finish`` completes it
    and moves it into place. Leaving the ``with`` block without ``finish`` (an error, a
    cancel) removes the temporary file. The container follows the suffix (.mp4, .mov,
    .mkv); frames are uint8 RGB, or uint16 RGB with white at color.RGB48_WHITE for
    10-bit output, written as BT.709 limited range.

    Color conversion, encoding and muxing run on a background thread, so the encoder
    works while the model computes the next frames (a CPU encoder at 4K took as long
    per frame as the model). ``write`` hands frames over through a short queue and
    raises the thread's error, if it had one. Every wait has a short timeout, so Ctrl+C
    (and "cancel") interrupts it on Windows too.

    A CUDA frame is copied into a reused page-locked buffer on a separate stream,
    without waiting for the GPU: the thread waits for the copy, so the caller can queue
    the next frame's work while this one finishes.

    The thread also writes what the encoder still holds at the end, so a cancel works
    there too: SVT-AV1 is busy with that for tens of seconds at 4K, up to 10 s of it in
    one call. An error or a cancel does not wait for such a call to return. Nor is the
    encoder freed unless it finished: freeing SVT-AV1 waits for all the frames it holds
    (80 s for 40 frames at 4K). It ends with the process.
    """

    STOP_SECONDS = 1  # how long to wait for the thread after an error or a cancel

    def __init__(self, path, rate, encoder, *, prefix, queue_frames=4):
        """``prefix`` starts the temporary file's name; up to ``queue_frames`` frames
        wait for the encoder."""
        self.path, self.rate, self.encoder = Path(path), Fraction(rate), encoder
        self.prefix, self.queue_frames = prefix, queue_frames
        self.container = self.stream = self.temporary = None
        self.to_yuv = YUVEncoderInput(encoder.encoder_pixel_format)
        self.frames = 0  # frames handed to write()
        self.encoded = 0  # frames the thread has encoded
        self.error = None
        self.queue = queue.Queue(maxsize=queue_frames)
        self.stop = threading.Event()
        self.container_lock = threading.Lock()  # the thread uses it, __exit__ closes it
        self.thread = None
        self.copy_stream = None
        self.buffers = None  # free page-locked buffers for CUDA frames

    def __enter__(self):
        suffix = self.path.suffix.lower()
        if suffix not in CONTAINER_FORMATS:
            raise ValueError(f"Output must end with {' / '.join(CONTAINER_FORMATS)}.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            prefix=self.prefix, suffix=suffix, dir=self.path.parent, delete=False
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
        self.thread = threading.Thread(target=self._run, name="video-writer", daemon=True)
        self.thread.start()
        return self

    def write(self, frame):
        """Queue uint8 or uint16 RGB [H,W,3]: a NumPy array, or a CPU or CUDA tensor."""
        if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype not in (
            np.uint8, np.uint16, torch.uint8, torch.uint16
        ):
            raise ValueError("Expected uint8 or uint16 RGB [H,W,3].")
        if isinstance(frame, torch.Tensor) and frame.is_cuda:
            item = self._copy_from_gpu(frame)
        else:
            item = frame.numpy() if isinstance(frame, torch.Tensor) else frame
        self._put(item)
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
            for _ in range(self.queue_frames + 2):
                self.buffers.put(torch.empty(frame.shape, dtype=frame.dtype, pin_memory=True))
        while True:
            self._raise_error()
            try:
                buffer = self.buffers.get(timeout=0.1)
                break
            except queue.Empty:
                continue
        if buffer.shape != frame.shape or buffer.dtype != frame.dtype:
            raise ValueError("Output dimensions changed.")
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
                    self._flush()
                    return
                if isinstance(item, tuple):  # a CUDA frame being copied
                    buffer, copied = item
                    copied.synchronize()
                    self._encode(buffer.numpy())
                    self.buffers.put(buffer)
                else:
                    self._encode(item)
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
            # Never freed unless _flush() finishes; see the class.
            ctypes.pythonapi.Py_IncRef(ctypes.py_object(stream.codec_context))
            if self.encoder.hevc and self.path.suffix.lower() in (".mp4", ".mov"):
                stream.codec_context.codec_tag = "hvc1"  # for Apple players
            self.stream = stream
        if (height, width) != (self.stream.height, self.stream.width):
            raise ValueError("Output dimensions changed.")
        yuv = self.to_yuv(rgb)
        # The filter graph's frames carry its 1/1000 time base: number them in
        # the encoder's, 1/fps (add_stream's rate), instead.
        yuv.time_base = 1 / self.rate
        yuv.pts = self.encoded
        self._mux(self.stream.encode(yuv))
        self.encoded += 1

    def _flush(self):
        """Write what the encoder still holds; once it has, it may be freed."""
        if self.stream is None:
            return
        self._mux(self.stream.encode_lazy(None))
        if not self.stop.is_set():
            ctypes.pythonapi.Py_DecRef(ctypes.py_object(self.stream.codec_context))

    def _mux(self, packets):
        for packet in packets:
            with self.container_lock:
                if self.stop.is_set():
                    return
                self.container.mux(packet)

    def _join(self):
        while self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=0.1)

    def finish(self, overwrite=False):
        """Encode what is queued and move the finished video into place, over an
        existing file only with ``overwrite``."""
        self._put(None)
        self._join()
        self._raise_error()
        if self.stream is None:
            raise ValueError("Cannot write an empty video.")
        container, self.container = self.container, None
        container.close()
        publish(self.temporary, self.path, overwrite)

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
