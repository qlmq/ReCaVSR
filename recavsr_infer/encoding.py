# Added in this fork (2026-12-21). Licensed under the Apache License, Version 2.0,
# like the rest of ReCaVSR (see LICENSE). Adapted from the RelayVSR fork's
# refvsr_inference/encoding.py (Apache License 2.0).
"""Output video encoders: the codec table, per-codec defaults and validation.

The same file in the RelayVSR, ReCaVSR and SwiftVR forks except for the part marked as
the engine's below: change them together. The option names follow FlashVSR+
(``--video-codec``, ``--video-preset``, ``--video-tune``, ...). The engine's own codec
defaults to its original settings (below); the other codecs, which the originals do
not have, to a quality that should be close to it (estimated, not measured). Tuning
beyond that is up to the caller, through the options.
"""

from __future__ import annotations

import ctypes
import os
import re
import shlex
import warnings
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import cache
from pathlib import Path

import av
import av.logging
import numpy as np

from .color import tag_bt709

# --- This engine's part; the rest is the same in RelayVSR, ReCaVSR and SwiftVR. ---
# With nothing given: ReCaVSR's original settings, libx264 medium, CRF 18, no tune,
# 8-bit 4:2:0.
DEFAULT_VIDEO_CODEC = "libx264"
X264_PRESET = "medium"
X265_PIXEL_FORMAT = "yuv420p10le"
# --- End of the engine's part. ---

X26X_PRESETS = (
    "ultrafast", "superfast", "veryfast", "faster", "fast",
    "medium", "slow", "slower", "veryslow", "placebo",
)
NVENC_PRESETS = ("p1", "p2", "p3", "p4", "p5", "p6", "p7")
SVTAV1_PRESETS = tuple(str(preset) for preset in range(14))  # 0 is the slowest

X264_TUNES = (
    "none", "film", "animation", "grain", "stillimage", "psnr", "ssim", "fastdecode",
    "zerolatency",
)
X265_TUNES = ("none", "grain", "psnr", "ssim", "fastdecode", "zerolatency", "animation")
NVENC_TUNES = ("none", "hq", "uhq", "ll", "ull", "lossless")
H264_NVENC_TUNES = ("none", "hq", "ll", "ull", "lossless")  # uhq is HEVC / AV1 only
# SVT-AV1 takes its tune as a number in svtav1-params; IQ (3) cannot do this kind of
# encode.
SVTAV1_TUNE_IDS = {"vq": 0, "psnr": 1, "ssim": 2, "ms-ssim": 4, "vmaf": 5}

# Constant-quality NVENC: VBR with CQ and no bitrate target, a full-resolution
# second pass, spatial and temporal AQ, 20 frames of lookahead, and four
# B-frames, half of them references. Lookahead costs VRAM (FlashVSR+ measured
# about 2.2 GiB for AV1 at 4K with 20 frames).
NVENC_OPTIONS = {
    "rc": "vbr", "b": "0", "multipass": "fullres", "spatial-aq": "1", "temporal-aq": "1",
    "aq-strength": "8", "rc-lookahead": "20", "b_ref_mode": "middle", "bf": "4",
}
# Without a ceiling, hevc_nvenc with multipass and uhq caps a 4K encode near
# 21 Mbps and ignores CQ (measured in FlashVSR+); 80 Mbps leaves CQ 16 free.
HEVC_NVENC_RATE_LIMIT = {"maxrate": "80M", "bufsize": "160M"}
# More bits for low-contrast blocks (FlashVSR+'s choice), and parallelism level 5: the
# same output as 6 (SVT-AV1's choice with 32 CPU threads) at about 5% less speed and
# about half the memory (see VideoEncoder.cpu_memory).
SVTAV1_PARAMS = {"enable-variance-boost": "1", "lp": "5"}
# The CPU memory SVT-AV1 reserves, 10-bit with lp 5: 0.4 GiB plus this many GiB per
# million pixels, by preset (up to the first number). Measured with PyAV 19.1 from 540p
# to 4K, over the 150 frames after which it grows no more: 9.4 GiB at 4K with preset 6.
SVTAV1_MEMORY_PER_MEGAPIXEL = ((2, 1.45), (5, 1.3), (7, 1.09), (13, 0.75))
# Relative to lp 5; 6 and higher, and 0 (automatic: 6 with 32 CPU threads), take 1.8
# times as much. 8-bit takes 0.68 times as much as 10-bit.
SVTAV1_LP_MEMORY = {1: 0.31, 2: 0.43, 3: 0.55, 4: 0.78, 5: 1.0}
SVTAV1_LP_MEMORY_MAX = 1.8
# FFV1 version 3: range coder with the large context model, every frame a
# keyframe, 24 slices encoded in parallel, each with a CRC.
FFV1_OPTIONS = {"level": "3", "coder": "1", "context": "1", "g": "1", "slices": "24", "slicecrc": "1"}

CONTAINER_FORMATS = {".mp4": "mp4", ".mov": "mov", ".mkv": "matroska"}
_AV1_CONTAINERS = (".mp4", ".mkv")  # FFmpeg writes no AV1 to .mov

# Accepted --video-pix-fmt names -> the encoder's own pixel format.
_X26X_FORMATS = {
    "yuv420p": "yuv420p", "yuv420p10le": "yuv420p10le",
    "yuv422p10le": "yuv422p10le", "yuv444p10le": "yuv444p10le",
}
_NVENC_10BIT_FORMATS = {"yuv420p": "yuv420p", "yuv420p10le": "p010le"}


@dataclass(frozen=True)
class CodecSpec:
    """What one --video-codec accepts and defaults to."""

    family: str  # x264 | x265 | nvenc | svtav1 | ffv1
    pixel_formats: dict[str, str]
    pixel_format: str
    presets: tuple[str, ...] = ()
    preset: str | None = None  # None: no presets (FFV1)
    quality: float | None = None  # CRF or CQ; None: lossless (FFV1)
    max_quality: int = 51
    whole_quality: bool = False  # the encoder takes no fractions
    tunes: tuple[str, ...] = ()
    tune: str | None = None  # None: no tunes (FFV1)
    options: dict[str, str] = field(default_factory=dict)
    params_option: str | None = None  # the encoder's option of "key=value:..." parameters
    params: dict[str, str] = field(default_factory=dict)  # built-in ones
    min_threads: int | None = None  # for --video-threads; None: it does not apply
    containers: tuple[str, ...] = tuple(CONTAINER_FORMATS)


CODECS = {
    "libx264": CodecSpec(
        "x264", {**_X26X_FORMATS, "yuv444p": "yuv444p"}, "yuv420p",
        X26X_PRESETS, X264_PRESET, 18.0, tunes=X264_TUNES, tune="none",
        params_option="x264-params", min_threads=0,
    ),
    "libx265": CodecSpec(
        "x265", _X26X_FORMATS, X265_PIXEL_FORMAT, X26X_PRESETS, "medium", 20.0,
        tunes=X265_TUNES, tune="none",
        params_option="x265-params", params={"log-level": "warning"}, min_threads=1,
    ),
    "hevc_nvenc": CodecSpec(
        "nvenc", _NVENC_10BIT_FORMATS, "yuv420p10le", NVENC_PRESETS, "p5", 21.0,
        tunes=NVENC_TUNES, tune="hq", options={**NVENC_OPTIONS, **HEVC_NVENC_RATE_LIMIT},
    ),
    # 10-bit H.264 NVENC needs an RTX 50 series GPU, so it is not offered.
    "h264_nvenc": CodecSpec(
        "nvenc", {"yuv420p": "yuv420p", "yuv444p": "yuv444p"}, "yuv420p", NVENC_PRESETS,
        "p5", 19.0, tunes=H264_NVENC_TUNES, tune="hq", options=NVENC_OPTIONS,
    ),
    # AV1 NVENC (RTX 40 series and newer): CQ 0-63, 4:2:0 only.
    "av1_nvenc": CodecSpec(
        "nvenc", _NVENC_10BIT_FORMATS, "yuv420p10le", NVENC_PRESETS, "p5", 26.0,
        max_quality=63, tunes=NVENC_TUNES, tune="hq", options=NVENC_OPTIONS,
        containers=_AV1_CONTAINERS,
    ),
    # AV1 on the CPU: whole CRF 0-63, 4:2:0 only.
    "libsvtav1": CodecSpec(
        "svtav1", {"yuv420p": "yuv420p", "yuv420p10le": "yuv420p10le"}, "yuv420p10le",
        SVTAV1_PRESETS, "6", 25.0, max_quality=63, whole_quality=True,
        tunes=tuple(SVTAV1_TUNE_IDS), tune="vq",
        params_option="svtav1-params", params=SVTAV1_PARAMS, containers=_AV1_CONTAINERS,
    ),
    # Lossless, intra-only; Matroska, or MP4 (FFmpeg 8.0 and newer write FFV1 into it).
    "ffv1": CodecSpec(
        "ffv1", {**_X26X_FORMATS, "yuv444p": "yuv444p"}, "yuv420p10le",
        options=FFV1_OPTIONS, containers=(".mkv", ".mp4"), min_threads=0,
    ),
}
VIDEO_CODECS = tuple(CODECS)
PIXEL_FORMATS = tuple(dict.fromkeys(name for spec in CODECS.values() for name in spec.pixel_formats))
PRESETS = X26X_PRESETS + NVENC_PRESETS + SVTAV1_PRESETS
TUNES = tuple(dict.fromkeys(name for spec in CODECS.values() for name in spec.tunes))
# The longest side NVENC opens (RTX 40).
NVENC_MAX_SIDE = {"h264_nvenc": 4096, "hevc_nvenc": 8192, "av1_nvenc": 8192}
# What FFmpeg's encoders say, as a warning only, about parameters they then ignore.
_IGNORED_PARAMETER = re.compile("Unknown option|Invalid value for|Error parsing option")


def _quiet_svtav1():
    """Keep SVT-AV1's warnings and errors but not the 20 lines it prints whenever it
    opens, piece by piece, which could land inside a progress line where stdout and
    stderr share a pipe. A SVT_LOG set by the user wins."""
    level = os.environ.setdefault("SVT_LOG", "2")
    if os.name == "nt":
        # PyAV's library reads the environment of another C runtime than Python's.
        ctypes.CDLL("msvcrt")._putenv(f"SVT_LOG={level}".encode())


@cache
def _option_names(codec):
    options = av.CodecContext.create(codec, "w").supported_options
    return {option.name for option in (*options.generic, *options.private)}


def _parse_params(option, text):
    """The dict of "key=value:key=value"."""
    params = {}
    for item in text.split(":"):
        key, equals, value = (part.strip() for part in item.partition("="))
        if not key and not equals:
            continue  # empty, or a stray colon
        if not key or not value:
            raise ValueError(f"--{option}: '{item.strip()}' is not key=value.")
        params.pop(key, None)  # the last one counts, also in the order
        params[key] = value
    return params


def _parse_nvenc_options(codec, text):
    """The dict of "-name value -name value", as on FFmpeg's command line."""
    try:
        words = shlex.split(text)
    except ValueError as error:
        raise ValueError(f"--nvenc-options: {error}.") from error
    options, known = {}, _option_names(codec)
    for index in range(0, len(words), 2):
        word = words[index]
        if len(word) < 2 or word[0] != "-" or index + 1 == len(words):
            raise ValueError(
                f"--nvenc-options must be pairs of -name value; '{word}' is not part of one."
            )
        name = re.sub(r":v(:0)?$", "", word[1:])  # "-b:v" is the option "b"
        if name not in known:
            # FFmpeg versions differ in the spelling (spatial_aq, spatial-aq).
            spellings = {name.replace("_", "-"), name.replace("-", "_")} & known
            if not spellings:
                raise ValueError(f"--nvenc-options: {codec} has no option '{name}'.")
            name = spellings.pop()
        options.pop(name, None)
        options[name] = words[index + 1]
    return options


def _per_codec(key):
    values = ((codec, getattr(spec, key)) for codec, spec in CODECS.items())
    return ", ".join(
        f"{codec} {value:g}" if isinstance(value, float) else f"{codec} {value}"
        for codec, value in values
        if value is not None
    )


def add_video_encoder_args(parser):
    group = parser.add_argument_group("output video encoding")
    group.add_argument(
        "--video-codec", choices=VIDEO_CODECS, default=DEFAULT_VIDEO_CODEC,
        help="CPU libx264 / libx265 / libsvtav1, GPU hevc_nvenc / h264_nvenc / av1_nvenc "
        "(RTX 40 series and newer), or lossless ffv1 (.mkv or .mp4 output; AV1 not .mov) "
        f"(default: {DEFAULT_VIDEO_CODEC})",
    )
    group.add_argument(
        "--video-preset", choices=PRESETS,
        help="ultrafast-placebo for x264 / x265, p1-p7 for NVENC, 0-13 (0 is "
        "the slowest) for libsvtav1; not for ffv1 "
        f"(default: {_per_codec('preset')})",
    )
    group.add_argument(
        "--video-quality", type=float,
        help="CRF for x264 / x265 / libsvtav1, CQ for NVENC (0-51, av1_nvenc 0-63, "
        "libsvtav1 0-63 without fractions); lower is higher "
        f"quality; not for ffv1 (default: {_per_codec('quality')})",
    )
    group.add_argument(
        "--video-tune", choices=TUNES,
        help="; ".join(f"{codec}: {' '.join(spec.tunes)}" for codec, spec in CODECS.items()
                       if spec.tunes)
        + f"; not for ffv1 (default: {_per_codec('tune')})",
    )
    group.add_argument(
        "--video-threads", type=int,
        help="thread pool size of libx265 (pools, 1 or more), or threads of libx264 and ffv1 "
        "(0: automatic); not for the others (default: automatic)",
    )
    group.add_argument(
        "--x265-params", default="", metavar="KEY=VALUE:...",
        help="more libx265 parameters; they override the built-in ones. Like the next three "
        "options, ignored with other codecs",
    )
    group.add_argument(
        "--x264-params", default="", metavar="KEY=VALUE:...",
        help="more libx264 parameters, likewise",
    )
    group.add_argument(
        "--svtav1-params", default="", metavar="KEY=VALUE:...",
        help="more SVT-AV1 parameters, likewise; lp (default 5) also sets its memory use",
    )
    group.add_argument(
        "--nvenc-options", default="", metavar="OPTIONS",
        help='more FFmpeg options for the NVENC encoders, such as --nvenc-options="-bf 4 '
        '-rc-lookahead 48" (with the equals sign); they override all others',
    )
    group.add_argument(
        "--video-pix-fmt", choices=PIXEL_FORMATS,
        help="output pixel format; 10-bit keeps the model's output at 16 bits per channel "
        f"until the encoder and reduces banding (default: {_per_codec('pixel_format')}; "
        "4:4:4 instead when the output's width or height is odd)",
    )


@dataclass(frozen=True)
class VideoEncoder:
    codec: str = DEFAULT_VIDEO_CODEC
    preset: str | None = None
    quality: float | None = None
    pixel_format: str | None = None
    tune: str | None = None
    threads: int | None = None
    x265_params: str = ""
    x264_params: str = ""
    svtav1_params: str = ""
    nvenc_options: str = ""
    odd_size: bool = False  # an odd width or height: only 4:4:4 keeps every pixel

    @classmethod
    def from_args(cls, args):
        return cls(
            args.video_codec, args.video_preset, args.video_quality, args.video_pix_fmt,
            args.video_tune, args.video_threads, args.x265_params, args.x264_params,
            args.svtav1_params, args.nvenc_options,
        )

    def for_size(self, height, width):
        """This encoder for the output size, checked against it (else found out only
        after the models load and the first frames are done)."""
        limit = NVENC_MAX_SIDE.get(self.codec)
        if limit is not None and max(height, width) > limit:
            raise ValueError(
                f"{self.codec} encodes at most {limit} pixels per side; the output is "
                f"{width}x{height}."
            )
        encoder = replace(self, odd_size=bool(height % 2 or width % 2))
        if encoder.odd_size and "444" not in encoder.resolved_pixel_format:
            raise ValueError(
                f"A {width}x{height} output (odd size) needs a 4:4:4 pixel format, which "
                f"{self.codec} was not given or does not have; change the output size, "
                "--video-pix-fmt or --video-codec."
            )
        return encoder

    @property
    def spec(self):
        return CODECS[self.codec]

    @property
    def resolved_preset(self):
        return self.preset or self.spec.preset

    @property
    def resolved_quality(self):
        return self.spec.quality if self.quality is None else self.quality

    @property
    def resolved_tune(self):
        return self.tune or self.spec.tune

    @property
    def extra(self):
        """The text of the extra parameters or options that go with this codec."""
        texts = {
            "x265": self.x265_params, "x264": self.x264_params,
            "svtav1": self.svtav1_params, "nvenc": self.nvenc_options,
        }
        return texts.get(self.spec.family, "").strip()

    @property
    def lossless(self):
        """FFV1, or NVENC's lossless tune (from --video-tune or --nvenc-options)."""
        return self.spec.quality is None or self.options().get("tune") == "lossless"

    @property
    def resolved_pixel_format(self):
        if self.pixel_format is not None:
            return self.pixel_format
        default = self.spec.pixel_format
        full_chroma = default.replace("420", "444")
        if self.odd_size and full_chroma in self.spec.pixel_formats:
            return full_chroma
        return default

    @property
    def encoder_pixel_format(self):
        return self.spec.pixel_formats[self.resolved_pixel_format]

    @property
    def high_bit_depth(self):
        """True when frames should reach the encoder as 16-bit RGB."""
        return "10" in self.resolved_pixel_format

    @property
    def hevc(self):
        return self.codec in ("libx265", "hevc_nvenc")

    def validate(self, output):
        spec = self.spec
        if self.codec not in av.codecs_available:
            raise ValueError(f"This PyAV build has no {self.codec} encoder.")
        suffix = Path(output).suffix.lower()
        if suffix not in spec.containers:
            raise ValueError(
                f"{self.codec} output must end with {' / '.join(spec.containers)}, not {suffix or 'nothing'}."
            )
        if self.preset is not None and self.preset not in spec.presets:
            raise ValueError(f"--video-preset {self.preset} is not for {self.codec}.")
        if self.quality is not None:
            if spec.quality is None:
                raise ValueError(f"--video-quality is not for {self.codec} (lossless).")
            if not 0 <= self.quality <= spec.max_quality:
                raise ValueError(f"--video-quality for {self.codec} must be 0-{spec.max_quality}.")
            if spec.whole_quality and self.quality != int(self.quality):
                raise ValueError(f"--video-quality for {self.codec} must be a whole number.")
        if self.tune is not None and self.tune not in spec.tunes:
            choices = f"choose {' / '.join(spec.tunes)}" if spec.tunes else "it has none"
            raise ValueError(f"--video-tune {self.tune} is not for {self.codec}; {choices}.")
        if self.threads is not None:
            if spec.min_threads is None:
                hint = "; use --svtav1-params lp=N" if spec.family == "svtav1" else ""
                raise ValueError(f"--video-threads is not for {self.codec}{hint}.")
            if self.threads < spec.min_threads:
                raise ValueError(
                    f"--video-threads for {self.codec} must be {spec.min_threads} or more."
                )
        if not self.extra.isascii():
            raise ValueError(f"The extra parameters for {self.codec} must be plain ASCII.")
        self.options()  # raises for malformed extra parameters
        if self.pixel_format is not None and self.pixel_format not in spec.pixel_formats:
            raise ValueError(
                f"--video-pix-fmt {self.pixel_format} is not for {self.codec}; "
                f"choose {' / '.join(spec.pixel_formats)}."
            )

    def cpu_memory(self, height, width):
        """Bytes of CPU memory the encoder reserves when it opens, however long the
        video, where that is a lot (SVT-AV1), else 0. About 2/3 of it gets used."""
        if self.spec.family != "svtav1":
            return 0
        preset = int(self.resolved_preset)
        per_megapixel = next(
            value for last, value in SVTAV1_MEMORY_PER_MEGAPIXEL if preset <= last
        )
        level = self.params()["lp"]
        scale = SVTAV1_LP_MEMORY.get(int(level) if level.isdecimal() else 0, SVTAV1_LP_MEMORY_MAX)
        if not self.high_bit_depth:
            scale *= 0.7
        return int((0.4 + per_megapixel * height * width / 1e6) * scale * 2**30)

    def params(self):
        """The "key=value" parameters: the built-in ones, then the extra ones, which win."""
        spec = self.spec
        params = dict(spec.params)
        if spec.family == "svtav1":
            params = {"tune": str(SVTAV1_TUNE_IDS[self.resolved_tune]), **params}
        elif spec.family == "x265" and self.threads is not None:
            params["pools"] = str(self.threads)
        for key, value in _parse_params(spec.params_option, self.extra).items():
            params.pop(key, None)
            params[key] = value
        return params

    def options(self, **params):
        """The encoder's options; ``params`` are added to its parameters."""
        spec = self.spec
        options = dict(spec.options)
        if spec.preset is not None:
            options["preset"] = self.resolved_preset
        if self.resolved_tune not in (None, "none") and spec.family != "svtav1":
            options["tune"] = self.resolved_tune
        if spec.family in ("x264", "x265", "svtav1"):
            options["crf"] = f"{self.resolved_quality:g}"
        elif spec.family == "nvenc":
            options["cq"] = f"{self.resolved_quality:g}"
            extra = _parse_nvenc_options(self.codec, self.extra)
            if extra.get("tune", self.resolved_tune) == "lossless":
                # NVENC refuses to open with both.
                options = {key: value for key, value in options.items() if "aq" not in key}
            options.update(extra)
        if spec.params_option is not None:
            params = {**self.params(), **params}
            if params:
                options[spec.params_option] = ":".join(f"{k}={v}" for k, v in params.items())
        return options

    def configure(self, context, width, height):
        """Set up a video CodecContext (a stream's) for frames of this size."""
        if self.spec.family == "svtav1":
            _quiet_svtav1()
        context.width, context.height = width, height
        context.pix_fmt = self.encoder_pixel_format
        context.options = self.options()
        # 0 is automatic. libx265 takes the threads as a parameter (pools).
        context.thread_count = 0 if self.spec.family == "x265" else self.threads or 0
        tag_bt709(context)

    def preflight(self, fps):
        """Encode one small frame, so an unusable encoder (no NVENC GPU, bad
        option) fails before the models load. Also an error: options that PyAV
        or FFmpeg would only warn about and then ignore."""
        context = av.CodecContext.create(self.codec, "w")
        context.time_base = 1 / Fraction(fps)
        context.framerate = Fraction(fps)
        dtype, source = (np.uint16, "rgb48le") if self.high_bit_depth else (np.uint8, "rgb24")
        frame = av.VideoFrame.from_ndarray(np.zeros((256, 256, 3), dtype), format=source)
        frame = frame.reformat(format=self.encoder_pixel_format)
        frame.pts = 0
        level, skip = av.logging.get_level(), av.logging.get_skip_repeated()
        av.logging.set_level(av.logging.WARNING)
        av.logging.set_skip_repeated(False)
        try:
            with av.logging.Capture() as logs, warnings.catch_warnings():
                warnings.simplefilter("ignore")  # PyAV's on unused options: checked below
                try:
                    self.configure(context, 256, 256)
                    if self.spec.family == "x265":  # x265 warns about the small size
                        context.options = self.options(**{"log-level": "error"})
                    context.encode(frame)
                    context.encode(None)
                except Exception as error:
                    messages = (" ".join(message.split()) for _, _, message in logs)
                    reason = "; ".join(m for m in messages if m and "deprecated" not in m)
                    raise RuntimeError(
                        f"Test encode with {self.describe()} failed: "
                        f"{reason or error}{self._hint()}"
                    ) from error
        finally:
            av.logging.set_level(level)
            av.logging.set_skip_repeated(skip)
        ignored = [message.strip() for _, _, message in logs if _IGNORED_PARAMETER.search(message)]
        # Once open, the context lists the options nobody took.
        ignored += [f"Unknown option: {name}" for name in context.options]
        if ignored:
            raise ValueError(f"{self.codec} does not accept its options: {'; '.join(ignored)}")

    def _hint(self):
        """What NVENC leaves out when it refuses to open."""
        options = self.options()
        if options.get("tune") == "uhq" and options.get("bf") in ("0", "1", "2", "3"):
            return " (tune uhq needs 4 or more B-frames; use --video-tune hq with fewer)"
        return ""

    def describe(self):
        parts = [self.codec]
        if self.spec.preset is not None:
            parts.append(self.resolved_preset)
        if self.resolved_tune not in (None, "none", "lossless"):
            parts.append(self.resolved_tune)
        if self.lossless:
            parts.append("lossless")
        else:
            name = "cq" if self.spec.family == "nvenc" else "crf"
            parts.append(f"{name} {self.resolved_quality:g}")
        parts.append(self.resolved_pixel_format)
        if self.threads is not None:
            parts.append(f"threads {self.threads}")
        if self.extra:
            parts.append(f"extra {self.extra}")
        return ", ".join(parts)  # ASCII: stdout may be a cp932 pipe on Windows
