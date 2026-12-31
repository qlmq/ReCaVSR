# Added in this fork (2026-12-21). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE). Adapted from the RelayVSR fork's
# refvsr_inference/color.py (Apache License 2.0).
"""YUV <-> RGB conversion with the right matrix, range and chroma siting.

The same file in the RelayVSR, ReCaVSR, SwiftVR and SeedVR forks: change them together.

PyAV's ``to_ndarray`` / ``from_ndarray`` convert with swscale's defaults:
BT.601 whatever the tags say, centered chroma, and no tags on the result.
HD sources are BT.709, and players read untagged HD video as BT.709, so the
colors shifted twice. These converters run swscale through a ``scale`` filter
graph with every parameter given explicitly, as FlashVSR+ does with zscale:

* input: the stream's matrix and range tags; untagged video is BT.709 from
  720 lines up and BT.601 below. 4:2:0 / 4:2:2 chroma is left-sited (the
  MPEG-2 / H.264 / HEVC convention), JPEG-range ``yuvj`` formats centered.
* output: BT.709, limited range, left-sited chroma, tagged BT.709 (matrix,
  primaries, transfer) and limited range. Only matrix and range are converted;
  primaries and transfer are passed through unchanged as BT.709.
"""

from __future__ import annotations

from fractions import Fraction

import av
import av.filter
import numpy as np

# AVColorSpace -> the scale filter's color matrix names.
_MATRICES = {
    1: "bt709", 4: "fcc", 5: "bt470", 6: "smpte170m", 7: "smpte240m", 9: "bt2020", 10: "bt2020",
}
_FULL_RANGE = 2  # AVCOL_RANGE_JPEG
# AVColorTransferCharacteristic values of HDR video (PQ, HLG).
HDR_TRANSFERS = {16: "PQ (SMPTE 2084)", 18: "HLG (ARIB STD-B67)"}
BT709 = 1  # AVCOL_SPC / AVCOL_PRI / AVCOL_TRC value of BT.709
LIMITED_RANGE = 1  # AVCOL_RANGE_MPEG
# White of 16-bit RGB for YUVEncoderInput. swscale scales rgb48 as 255 * 256,
# so 65535 came out as 10-bit Y 943 instead of 940; at 65280 it is 940.
RGB48_WHITE = 65280
# swscale reads 8-bit RGB 16 pixels at a time: up to 48 bytes past the end of an image whose
# width is not a multiple of 16. An array that it reads in place needs room for that.
ROOM_AFTER = 128
_FLAGS = "flags=bicubic+accurate_rnd+full_chroma_int+full_chroma_inp"


def _graph(width, height, source_format, target_format, scale_options):
    graph = av.filter.Graph()
    source = graph.add_buffer(
        width=width, height=height, format=source_format, time_base=Fraction(1, 1000)
    )
    scale = graph.add("scale", f"{scale_options}:{_FLAGS}")
    convert = graph.add("format", target_format)
    sink = graph.add("buffersink")
    source.link_to(scale)
    scale.link_to(convert)
    convert.link_to(sink)
    graph.configure()
    return graph


def input_matrix(frame):
    """(scale filter matrix name, full range?, tagged?) of a decoded frame."""
    tagged = frame.colorspace in _MATRICES
    if tagged:
        matrix = _MATRICES[frame.colorspace]
    else:
        matrix = "bt709" if frame.height >= 720 else "bt601"
    full = frame.color_range == _FULL_RANGE or frame.format.name.startswith("yuvj")
    return matrix, full, tagged


class RGBDecoder:
    """Decoded video frames -> RGB ndarrays (uint8 [H,W,3])."""

    def __init__(self):
        self.graph = self.key = None
        self.description = None

    def __call__(self, frame):
        name = frame.format.name
        if name.startswith(("rgb", "bgr", "gbr", "argb", "abgr")) or name in ("pal8",):
            self.description = "RGB"
            return frame.to_ndarray(format="rgb24")
        key = (frame.width, frame.height, name, frame.colorspace, frame.color_range)
        if key != self.key:
            matrix, full, tagged = input_matrix(frame)
            siting = "center" if name.startswith("yuvj") else "left"
            options = (
                f"in_color_matrix={matrix}:in_range={'pc' if full else 'tv'}"
                f":in_chroma_loc={siting}:out_range=pc"
            )
            self.graph = _graph(frame.width, frame.height, name, "rgb24", options)
            self.key = key
            self.description = (
                f"{matrix} {'full' if full else 'limited'} range"
                f"{'' if tagged else ' (untagged, chosen by height)'}"
            )
        self.graph.push(frame)
        return self.graph.pull().to_ndarray()


def probe_colors(path):
    """(how the input's colors are read, HDR transfer name or None), from its
    first frame; (None, None) when it cannot be decoded here."""
    try:
        with av.open(str(path)) as container:
            frame = next(container.decode(video=0))
    except Exception:
        return None, None
    decoder = RGBDecoder()
    decoder(frame)
    return decoder.description, HDR_TRANSFERS.get(frame.color_trc)


class YUVEncoderInput:
    """RGB ndarrays -> BT.709 limited-range frames in the encoder's pixel
    format, tagged BT.709. uint8 RGB has white at 255, uint16 RGB at
    RGB48_WHITE."""

    def __init__(self, pixel_format):
        self.pixel_format = pixel_format
        self.graph = self.key = self.copy = None

    def __call__(self, rgb, in_place=False):
        """``in_place`` saves a copy: for a contiguous array with ROOM_AFTER more values
        behind it in the same memory."""
        source = "rgb48le" if rgb.dtype.itemsize == 2 else "rgb24"
        height, width = rgb.shape[:2]
        if (width, height, source) != self.key:
            options = "in_range=pc:out_color_matrix=bt709:out_range=tv:out_chroma_loc=left"
            self.graph = _graph(width, height, source, self.pixel_format, options)
            self.key = (width, height, source)
            self.copy = None
        if not in_place:
            if self.copy is None:
                memory = np.empty(rgb.size + ROOM_AFTER, rgb.dtype)
                self.copy = memory[: rgb.size].reshape(rgb.shape)
            np.copyto(self.copy, rgb)
            rgb = self.copy
        # The frame reads this memory: from_ndarray's copy took longer than the conversion,
        # and it held the GIL, which the thread that feeds the GPU needs.
        frame = av.VideoFrame.from_numpy_buffer(rgb, format=source)
        self.graph.push(frame)
        out = self.graph.pull()
        out.colorspace = out.color_primaries = out.color_trc = BT709
        out.color_range = LIMITED_RANGE
        return out


def tag_bt709(context):
    """Tag an encoder's CodecContext as BT.709, limited range."""
    context.colorspace = context.color_primaries = context.color_trc = BT709
    context.color_range = LIMITED_RANGE
