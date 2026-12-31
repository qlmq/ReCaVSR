# Modified in this fork (2026-12-21): input and output are streamed instead of held in
# memory, output codec and pixel format options, color-managed input and output,
# --progress-json events and "cancel" on stdin, and streaming of the DiT blocks' weights
# from CPU memory (--dit-offload-blocks) so that 4K output fits on a 16 GB GPU; INT8
# linear layers and attention in the DiT (--dit-linear, --dit-attention); --height.
# 2026-12-22: PyTorch and the models are imported after the arguments are checked and the
# cancel watch has started; the writer and the progress lines are in their own modules, the
# same as RelayVSR's. 2026-12-24: INT8 for the LQ projection and FlashDecoder (--lq-proj,
# --decoder-precision); torch.compile is off by default. 2027-01-01: in INT8, the decoder's
# output is finished frames; loading and ending take less time.
"""Offline, single-GPU, streaming ReCaVSR inference."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

# Before torch allocates: growable segments, which can give back all the GPU memory they
# only cache (see trim_cached_memory). The output is the same; a user's value wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# Triton 3.9 fuses multiply-adds in kernels that do not say otherwise, and warns that
# 3.10 will not; keep fusing so that the output does not change with its version. Set
# before triton is imported; a value set by the user wins.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

# ruff: noqa: E402
# Only what checking the arguments needs. PyTorch and the models take about 3 s to
# import: main imports them after the cancel watch has started, so that --help, a
# wrong argument and a cancel right after the start are quick.
from recavsr_infer.color import RGB48_WHITE, probe_colors
from recavsr_infer.encoding import VideoEncoder, add_video_encoder_args
from recavsr_infer.progress import (
    CANCELED_EXIT_CODE,
    PROGRESS_PREFIX,
    emit_progress,
    print_line,
    run,
)
from recavsr_infer.runtime.constants import (
    BODY_RGB_FRAMES,
    DEFAULT_SPATIAL_WINDOW,
    ROPE_WINDOW_LATENTS,
    SPATIAL_TOKEN_STRIDE,
)
from recavsr_infer.sizing import scaled_size, size_for_height, validate_scale


def offload_count(value):
    if value == "auto":
        return value
    try:
        count = int(value)
    except ValueError:
        count = -1
    if count < 0:
        raise argparse.ArgumentTypeError("expected auto or a count >= 0")
    return count


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("checkpoints"),
        help="Model directory (default: checkpoints).",
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output video: .mp4, .mov or .mkv (no .mov for --video-codec ffv1 or "
        "libsvtav1).",
    )
    size = parser.add_mutually_exclusive_group()
    size.add_argument(
        "--scale",
        type=float,
        default=4.0,
        help="Spatial SR scale (default: 4). Positive decimals supported; dimensions round half-up.",
    )
    size.add_argument(
        "--height",
        type=int,
        help="Output height instead of a scale, such as 1080 or 2160. The width follows "
        "the input's display aspect ratio, rounded to an even number.",
    )
    parser.add_argument(
        "--color-fix",
        choices=("none", "adain", "wavelet"),
        default="none",
        help="Framewise color correction using matching LQ frames (default: none).",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--decoder", choices=("wan", "flashdecoder"), default="flashdecoder"
    )
    parser.add_argument(
        "--decoder-checkpoint",
        type=Path,
        help="FlashDecoder main-model safetensors (default: MODEL_DIR/flashdecoder.safetensors).",
    )

    parser.add_argument(
        "--window",
        nargs=2,
        type=int,
        default=DEFAULT_SPATIAL_WINDOW,
        metavar=("H", "W"),
        help="Self-attention window in spatial tokens, not pixels (default: 22 40).",
    )
    parser.add_argument(
        "--dit-linear",
        choices=("bf16", "int8"),
        default="bf16",
        help="Precision of the DiT blocks' linear layers. int8 is faster and halves the "
        "memory of the weights, and changes the output slightly (default: bf16).",
    )
    parser.add_argument(
        "--dit-attention",
        choices=("bf16", "int8"),
        default="bf16",
        help="Precision of the DiT blocks' self-attention. int8 (with FP16 values) is "
        "faster and changes the output slightly (default: bf16).",
    )
    parser.add_argument(
        "--lq-proj",
        choices=("bf16", "int8"),
        default="bf16",
        help="Precision of the projection of the input frames into the DiT. int8 is "
        "faster and changes the output slightly (default: bf16).",
    )
    parser.add_argument(
        "--decoder-precision",
        choices=("bf16", "int8"),
        default="bf16",
        help="Precision of FlashDecoder's linear layers and attention. int8 is faster "
        "and changes the output slightly (default: bf16).",
    )
    parser.add_argument(
        "--compile-blocks",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Compile DiT blocks with torch.compile: a few percent faster after a start "
        "that takes much longer, for very long videos. Not with --dit-linear int8 or "
        "--dit-attention int8 (default: off, unless --compile-mode is given).",
    )
    parser.add_argument(
        "--compile-decoder",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Compile Wan or FlashDecoder. Not with --decoder-precision int8 "
        "(default: off).",
    )
    parser.add_argument(
        "--channels-last-decoder",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Wan Conv3d layout (default: enabled for Wan, disabled for FlashDecoder).",
    )
    parser.add_argument(
        "--compile-mode",
        default="default",
        choices=("default", "reduce-overhead", "max-autotune-no-cudagraphs"),
        help="DiT compilation mode only; VAE compilation uses the default mode.",
    )
    parser.add_argument(
        "--dit-offload-blocks",
        type=offload_count,
        default="auto",
        metavar="N",
        help="How many of the 30 DiT blocks keep their weights in CPU memory and are "
        "copied to the GPU as they run; the output is the same (default: auto, the "
        "fewest that fit in the free GPU memory).",
    )
    parser.add_argument(
        "--dit-offload-kv",
        choices=("auto", "on", "off"),
        default="auto",
        help="Keep the DiT blocks' KV caches in CPU memory too; needs all 30 blocks' "
        "weights there (default: auto, only when the weights alone are not enough).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--frames", type=int)
    parser.add_argument(
        "--progress-json",
        action="store_true",
        help=f"Also print machine-readable progress lines ('{PROGRESS_PREFIX}{{json}}') "
        "with the events start, temporary, chunk (one per block) and done, and stop "
        f"like Ctrl+C (exit status {CANCELED_EXIT_CODE}) when a 'cancel' line arrives "
        "on stdin.",
    )
    add_video_encoder_args(parser)
    args = parser.parse_args(argv)
    if args.decoder == "flashdecoder" and args.decoder_checkpoint is None:
        args.decoder_checkpoint = args.model_dir / "flashdecoder.safetensors"
    int8 = "int8" in (args.dit_linear, args.dit_attention)
    if args.decoder_precision == "int8":
        if args.decoder != "flashdecoder":
            parser.error("--decoder-precision int8 only applies to flashdecoder.")
        if args.compile_decoder:
            parser.error("--compile-decoder does not go with --decoder-precision int8.")
    if int8 and args.compile_blocks:
        parser.error(
            "--compile-blocks does not go with --dit-linear int8 or --dit-attention int8."
        )
    if args.compile_blocks is None:
        args.compile_blocks = args.compile_mode != "default" and not int8
    if args.channels_last_decoder is None:
        args.channels_last_decoder = args.decoder == "wan"
    if args.decoder == "flashdecoder":
        if args.channels_last_decoder:
            parser.error(
                "FlashDecoder does not use the Wan Conv3d channels-last layout."
            )
    elif args.decoder_checkpoint is not None:
        parser.error("--decoder-checkpoint only applies to flashdecoder.")

    try:
        if args.height is None:
            args.scale = validate_scale(args.scale)
        elif args.height < 1:
            raise ValueError("--height must be positive.")
        else:
            args.scale = None
    except ValueError as error:
        parser.error(str(error))
    if min(args.window) < 1:
        parser.error("Spatial windows must be positive.")
    if args.compile_mode != "default" and not args.compile_blocks:
        parser.error("--compile-mode requires --compile-blocks.")
    report_path = args.output.with_suffix(args.output.suffix + ".json")
    if any(path.exists() or path.is_symlink() for path in (args.output, report_path)):
        parser.error("Output or its report already exists; choose a new output path.")
    try:
        VideoEncoder.from_args(args).validate(args.output)
    except ValueError as error:
        parser.error(str(error))
    if not args.input.exists():
        parser.error(f"Input does not exist: {args.input}")
    if args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0):
        parser.error("--fps must be finite and positive.")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive.")
    return args


class StepTimer:
    """GPU time of the DiT and decoder steps, summed as the steps finish."""

    def __init__(self):
        self.pending = deque()
        self.dit_ms = self.decode_ms = 0.0

    def add(self, dit_start, dit_end, decode_end):
        self.pending.append((dit_start, dit_end, decode_end))
        self.collect(wait=False)

    def collect(self, wait=True):
        while self.pending and (wait or self.pending[0][2].query()):
            start, middle, end = self.pending.popleft()
            end.synchronize()
            self.dit_ms += start.elapsed_time(middle)
            self.decode_ms += middle.elapsed_time(end)


def output_frames(decoded, size, items, lq, offset, args, encoder):
    """Decoded frames [1,3,T,H,W], which start at frame ``offset`` of the block and may
    reach beyond the output ``size`` and its last ``items`` -> integer RGB [H,W,3]
    tensors. Or [T,H,W,3], which are that already."""
    import numpy as np
    import torch

    from recavsr_infer.color_fix import adain_color_fix, wavelet_color_fix
    from recavsr_infer.video import quantize_rgb

    if not decoded.is_floating_point():
        yield from decoded[: len(items)]
        return
    decoded = decoded[:, :, : len(items), : size[0], : size[1]]
    items = items[: decoded.shape[2]]
    if not items:
        return
    white, dtype = (
        (RGB48_WHITE, torch.uint16) if encoder.high_bit_depth else (255, torch.uint8)
    )
    if args.color_fix == "wavelet":
        inputs = np.stack([original for _, original in items])
        yield from wavelet_color_fix(decoded, inputs, white, dtype)
        return
    if args.color_fix == "adain":
        frames, height, width = decoded.shape[-3:]
        reference = lq.tensor(torch.float32, offset, offset + frames)
        decoded = adain_color_fix(decoded, reference[..., :height, :width])
    for index in range(decoded.shape[2]):
        yield quantize_rgb(decoded[0, :, index], white, dtype)


def plan_memory(args, height, width, encoder, device):
    """Which part of the DiT stays in CPU memory, from the free GPU memory."""
    import torch

    from recavsr_infer.runtime.offload import MARGIN, free_gpu_memory, nvenc_bytes, plan_offload
    from recavsr_infer.weights import block_profile, validate_package

    validate_package(args.model_dir)
    # The decoder's weights too, before the DiT loads (else found out only after it).
    weights = (args.model_dir / "vae.safetensors" if args.decoder == "wan"
               else Path(args.decoder_checkpoint))
    if not weights.is_file() or weights.stat().st_size == 0:
        raise ValueError(f"Missing or empty model file for --decoder {args.decoder}: {weights}")
    block_bytes, actions = block_profile(
        args.model_dir, int8_linear=args.dit_linear == "int8"
    )
    blocks = None if args.dit_offload_blocks == "auto" else args.dit_offload_blocks
    if blocks is not None:
        blocks = min(blocks, len(actions))
    kv = None if args.dit_offload_kv == "auto" else args.dit_offload_kv == "on"
    if args.decoder == "wan" and blocks is None and kv is None:
        # Its memory use is not part of the estimate: leave it as much as possible.
        blocks, kv = len(actions), True
    torch.cuda.init()
    reserve = nvenc_bytes(height, width) if encoder.spec.family == "nvenc" else 0
    plan = plan_offload(
        height=height + (-height) % SPATIAL_TOKEN_STRIDE,
        width=width + (-width) % SPATIAL_TOKEN_STRIDE,
        block_bytes=block_bytes,
        actions=actions,
        free=free_gpu_memory(device),
        limit=torch.cuda.mem_get_info(device)[0],
        reserve=reserve,
        blocks=blocks,
        kv=kv,
        int8=args.decoder == "flashdecoder" and all(
            precision == "int8"
            for precision in (
                args.dit_linear, args.dit_attention, args.lq_proj, args.decoder_precision
            )
        ),
        int8_attention=args.dit_attention == "int8",
    )
    print_line(f"Memory: {plan.describe()}")
    needed = plan.peak + reserve + MARGIN
    if needed > plan.free:
        # Not an error: the driver pages other programs' memory out, but that can take
        # longer than the work itself.
        print_line(
            f"Warning: this run needs about {needed / 2**30:.1f} GiB of GPU "
            f"memory and other programs leave {plan.free / 2**30:.1f} GiB free; it may be "
            "very slow or stand still until they are closed.",
            sys.stderr,
        )
    plan.check_cpu_memory(reserve, encoder.cpu_memory(height, width))
    return plan


def write_report(path: Path, report: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)


def main(args) -> None:
    import torch

    from recavsr_infer.media import FrameCount, prefetch, probe_input, read_frames
    from recavsr_infer.runtime.decoder import create_decoder_session, load_decoder
    from recavsr_infer.runtime.flashdecoder import decode_block
    from recavsr_infer.runtime.offload import BlockStreamer, spread, trim_cached_memory
    from recavsr_infer.runtime.transformer import TransformerSession
    from recavsr_infer.video import LQBlock, assemble_blocks, enlarge_frames
    from recavsr_infer.weights import load_model
    from recavsr_infer.writer import VideoWriter

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("This runtime requires an available CUDA device.")
    if device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device index is out of range: {device.index}")
    info = probe_input(args.input, args.fps)
    if args.height is None:
        height, width = scaled_size(info.height, info.width, args.scale)
    else:
        height, width = size_for_height(info, args.height)
    encoder = VideoEncoder.from_args(args).for_size(height, width)
    encoder.preflight(info.rate)
    print_line(f"Encoder: {encoder.describe()}, BT.709 limited range")
    colors = "RGB"
    if not args.input.is_dir():
        colors, hdr = probe_colors(args.input)
        if hdr is not None:
            print_line(
                f"Warning: the input is HDR ({hdr}); it is processed as SDR and written "
                "as BT.709 SDR, so its colors and brightness will be wrong.",
                sys.stderr,
            )
    print_line(f"Input colors: {colors or 'unknown'}")
    count = FrameCount(args.input)
    emit = args.progress_json
    total, exact = count.total(args.frames)
    emit_progress(
        emit,
        "start",
        input=str(args.input),
        output=str(args.output),
        total_frames=total,
        total_exact=exact,
    )
    compiled = [
        name
        for name, on in (("DiT", args.compile_blocks), ("decoder", args.compile_decoder))
        if on
    ]
    print_line(f"Output size: {width}x{height}")
    print_line(f"torch.compile: {' and '.join(compiled) or 'off'}")
    plan = plan_memory(args, height, width, encoder, device)
    report_path = args.output.with_suffix(args.output.suffix + ".json")
    # Only the blocks in flight are in memory: frames are decoded and enlarged ahead
    # on one thread, and encoded on another. Both sessions live across all blocks.
    frames = prefetch(
        enlarge_frames(
            read_frames(args.input, size=(info.height, info.width), limit=args.frames),
            height,
            width,
            keep_input=args.color_fix == "wavelet",
        ),
        depth=BODY_RGB_FRAMES,
    )
    try:
        with torch.inference_mode(), torch.cuda.device(device):
            streamed = spread(plan.blocks, 30)
            streamer = BlockStreamer(streamed, device) if streamed else None
            model = load_model(
                args.model_dir,
                device=device,
                streamer=streamer,
                int8_linear=args.dit_linear == "int8",
                int8_attention=args.dit_attention == "int8",
                int8_lq_proj=args.lq_proj == "int8",
                lq_scale=(height / info.height, width / info.width),
            )
            vae = load_decoder(
                args.model_dir,
                device=device,
                channels_last=args.channels_last_decoder,
                decoder=args.decoder,
                checkpoint_path=args.decoder_checkpoint,
                int8=args.decoder_precision == "int8",
            )
            transformer = TransformerSession(
                model,
                height + (-height) % SPATIAL_TOKEN_STRIDE,
                width + (-width) % SPATIAL_TOKEN_STRIDE,
                seed=args.seed,
                window=args.window,
                compile_blocks=args.compile_blocks,
                compile_mode=args.compile_mode,
                streamer=streamer,
                stream_kv=plan.kv,
                int8_attention=args.dit_attention == "int8",
            )
            finished = height, width, encoder.high_bit_depth
            decoder = create_decoder_session(
                vae,
                compile_decoder=args.compile_decoder,
                finished=finished if args.color_fix == "none" else None,
            )
            timer = StepTimer()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
            start_time = time.perf_counter()
            with VideoWriter(
                args.output, info.rate, encoder, prefix=".recavsr-",
                queue_frames=BODY_RGB_FRAMES,
            ) as writer:
                emit_progress(emit, "temporary", path=str(writer.temporary))
                block_time = start_time
                for index, (items, length) in enumerate(assemble_blocks(frames)):
                    lq = LQBlock(
                        [frame for frame, _ in items],
                        length,
                        device=device,
                        stem=getattr(decoder, "stem", None),
                    )
                    dit_start, dit_end, decode_end = [
                        torch.cuda.Event(enable_timing=True) for _ in range(3)
                    ]
                    dit_start.record()
                    latent = transformer.step(lq)
                    dit_end.record()
                    # The first block is three times as long as the others: give back
                    # the memory only it needed, also for NVENC, which opens with the
                    # first frame.
                    trim_cached_memory(device, always=index == 0)
                    offset = 0
                    for decoded in decode_block(decoder, latent, lq):
                        size, rest, first = (height, width), items[offset:], offset
                        for rgb in output_frames(
                            decoded, size, rest, lq, first, args, encoder
                        ):
                            writer.write(rgb)
                            offset += 1
                    del decoded, latent, lq
                    decode_end.record()
                    trim_cached_memory(device, always=index == 0)
                    timer.add(dit_start, dit_end, decode_end)
                    if offset != len(items):
                        raise RuntimeError("Decoder returned too few frames.")
                    now = time.perf_counter()
                    total, exact = count.total(args.frames, writer.frames)
                    print_line(
                        f"frames {writer.frames}" + (f"/{total}" if total else "")
                    )
                    emit_progress(
                        emit,
                        "chunk",
                        index=index,
                        frames=len(items),
                        produced=writer.frames,
                        seconds=round(now - block_time, 3),
                        total_frames=total,
                        total_exact=exact,
                    )
                    block_time = now
                torch.cuda.synchronize(device)
                elapsed = time.perf_counter() - start_time
                timer.collect()
                report = {
                    "input": str(args.input.resolve()),
                    "output": str(args.output.resolve()),
                    "frame_count": writer.frames,
                    "height": height,
                    "width": width,
                    "scale": height / info.height if args.scale is None else args.scale,
                    "decoder_source": getattr(
                        vae,
                        "decoder_source",
                        {"type": "wan", "source": "model package"},
                    ),
                    "input_height": info.height,
                    "input_width": info.width,
                    "input_colors": colors,
                    "size_rounding": "round-half-up independently per dimension",
                    "pixel_format": encoder.resolved_pixel_format,
                    "encoder": encoder.describe(),
                    "output_colors": "BT.709 limited range",
                    "fps": str(info.rate),
                    "settings": {
                        k: str(v) if isinstance(v, Path) else v
                        for k, v in vars(args).items()
                    },
                    "model_dir": str(args.model_dir.resolve()),
                    "decoder": args.decoder,
                    "dit_blocks_in_cpu_memory": plan.blocks,
                    "dit_kv_in_cpu_memory": plan.kv,
                    "torch": torch.__version__,
                    "gpu": torch.cuda.get_device_name(device),
                    "rolling_rope": {
                        "interval": ROPE_WINDOW_LATENTS,
                        "origin": "max(0, current_start + current_frames - 22)",
                    },
                    "model_loop_seconds_including_preprocessing_and_cpu_copy": elapsed,
                    "dit_ms_including_first_use_compile": timer.dit_ms,
                    "decode_color_fix_and_cpu_copy_ms_including_first_use_compile": (
                        timer.decode_ms
                    ),
                    "peak_allocated_gib": torch.cuda.max_memory_allocated(device)
                    / 2**30,
                    "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
                    "audio": "not copied",
                    "frame_rate_policy": "constant average input fps",
                }
                write_report(report_path, report)
                try:
                    writer.finish()
                except BaseException:
                    report_path.unlink(missing_ok=True)
                    raise
    finally:
        frames.close()
    # Up to the finished file, with what the encoder still held (as RelayVSR and FlashVSR+
    # count it); the report's model loop time stops before that.
    seconds = time.perf_counter() - start_time
    emit_progress(
        emit,
        "done",
        frames=writer.frames,
        fps=round(writer.frames / seconds, 4),
        output=str(args.output),
        inference_seconds=round(seconds, 3),
        vram_peak_gib=round(report["peak_allocated_gib"], 2),
        vram_reserved_peak_gib=round(report["peak_reserved_gib"], 2),
    )
    if emit:  # a front end: one line (the report is in the .json file beside the output)
        print_line(f"Saved {writer.frames} frames to {args.output} ({seconds:.2f}s); "
                   f"report: {report_path}")
    else:
        print_line(
            json.dumps({k: v for k, v in report.items() if k != "settings"}, indent=2)
        )


if __name__ == "__main__":
    arguments = parse_args()
    run(main, arguments, arguments.progress_json)
    sys.stdout.flush()
    os._exit(0)  # done: the interpreter's cleanup would take another 0.3 s
