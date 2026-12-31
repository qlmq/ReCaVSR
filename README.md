<div align="center">

<h1>ReCaVSR — 4K on a 16 GB GPU</h1>

<p>An unofficial fork of
<a href="https://github.com/kopperx/ReCaVSR">ReCaVSR</a>
for streaming video super-resolution up to 4K output on a consumer GPU.</p>

<p>
  <a href="#quick-start">Quick start</a> ·
  <a href="#options">Options</a> ·
  <a href="docs/README_ORIGINAL.md">Original README</a>
</p>

</div>

## Overview

[ReCaVSR](https://kopperx.github.io/ReCaVSR/)
([paper](https://arxiv.org/abs/2609.37831),
[models](https://huggingface.co/kopper/ReCaVSR)) by Xijun Wang, Xin Li, Suhang Yao,
Zirui Lang, Bingchen Li and Zhibo Chen is a one-step streaming video super-resolution
method built on Wan2.2. The method, visual results and citation are in the
[original README](docs/README_ORIGINAL.md).

This fork uses the same model and weights, and adds:

- **4K on 16 GB:** 960x540 to 3840x2160 runs on a 16 GB GPU. Part of the transformer stays
  in CPU memory when needed, without changing the output.
- **Videos of any length:** reading and writing are streaming too, so memory use does not
  grow with the length of the video.
- **Optional INT8:** the whole model can run in INT8, in about a quarter of the time per frame
  and with less GPU memory. The output changes slightly.
- **Output height:** `--height 1080` or `--height 2160` instead of a scale factor.
- **Correct colors:** the input's color matrix and range are followed, and the output is
  tagged BT.709.
- **Encoding:** H.264, HEVC, AV1 and lossless FFV1, on the CPU or with NVENC, in 8 or 10 bits.
- **For front ends:** machine-readable progress, and canceling through stdin.
- **Windows:** the lock file covers Windows as well as Linux.

## Requirements

- Windows or Linux x86-64 (this fork was tested on Windows only)
- An NVIDIA GPU and a driver that supports CUDA 13.2
- For 4K output, 16 GB of GPU memory and about 17 GiB of RAM; on Windows also about 40 GiB
  of free virtual memory (RAM and page file), which also counts GPU memory
- [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.11–3.13

## Quick start

1. Clone this repository and install the locked dependencies:

   ```bash
   git clone https://github.com/qlmq/ReCaVSR.git
   cd ReCaVSR
   uv sync --locked
   ```

2. Download the default model weights into `checkpoints/` (the optional Wan decoder and
   other model directories are described in the
   [original README](docs/README_ORIGINAL.md#pretrained-models)):

   ```bash
   uvx hf download kopper/ReCaVSR transformer.safetensors prompt.safetensors flashdecoder.safetensors --local-dir checkpoints
   ```

3. Upscale a video to 4K:

   ```bash
   uv run python inference.py --input input.mp4 --height 2160 --output output_4k.mp4
   ```

   Without `--height` or `--scale` the output is 4× the input. For faster runs, add
   `--dit-linear int8 --dit-attention int8 --lq-proj int8 --decoder-precision int8`.

The output has no audio. A JSON run report is written next to it, and existing files are not
overwritten. The first run takes about 30 seconds longer, to compile the kernels.

## Options

- `--scale 2` or `--scale 1.5` changes the spatial upscaling factor.
- `--height 1080` or `--height 2160` sets the output height instead. The width follows the
  input's display aspect ratio, also for videos whose pixels are not square (DVDs).
- `--device cuda:1` selects a different GPU.
- `--color-fix wavelet` or `--color-fix adain` enables color correction.
- `--model-dir /path/to/checkpoints` selects another model directory.
- `--frames 31` limits the run to a short preview.
- `--dit-linear int8`, `--dit-attention int8`, `--lq-proj int8` and `--decoder-precision int8`
  compute the transformer's linear layers, its attention, the projection of the input frames
  and FlashDecoder in INT8. They are independent. All four together take about 75%
  less time per block than the default (0.24 instead of 0.93 seconds for 8 frames at 1080p,
  0.91 instead of 3.65 at 4K), and about 5 GiB less GPU memory at 1080p. The output changes
  slightly: 42–49 dB PSNR against the default on seven clips, while the PSNR against the
  ground truth stayed within 0.05 dB below to 0.13 dB above the default's.
- `--compile-blocks` and `--compile-decoder` turn on `torch.compile`, which is off by default.
  It starts about 30 seconds later (minutes on the first run at an output size) and then runs
  2–3% faster, which pays from about 12,000 frames at 1080p and 2,000 at 4K. Compiled runs
  differ slightly from each other; without it, the output is the same on every run.
  `--compile-blocks` does not go with `--dit-linear int8` or `--dit-attention int8`, nor
  `--compile-decoder` with `--decoder-precision int8`.
- `--dit-offload-blocks` and `--dit-offload-kv` keep part of the transformer in CPU memory
  without changing the output. The default, `auto`, chooses from the free GPU memory.

### Output format

The output is `.mp4`, `.mov` or `.mkv`, tagged BT.709 limited range.

| `--video-codec` | `--video-preset` | `--video-quality` | `--video-pix-fmt` |
| --- | --- | --- | --- |
| `libx264` (default) | `medium` | CRF 18 | `yuv420p` |
| `libx265` | `medium` | CRF 20 | `yuv420p10le` |
| `hevc_nvenc` | `p5` | CQ 21 | `yuv420p10le` |
| `h264_nvenc` | `p5` | CQ 19 | `yuv420p` |
| `av1_nvenc` (`.mp4` and `.mkv` only) | `p5` | CQ 26 | `yuv420p10le` |
| `libsvtav1` (`.mp4` and `.mkv` only) | `6` (0–13, 0 is the slowest) | CRF 25 (0–63, whole numbers) | `yuv420p10le` |
| `ffv1` (lossless, `.mp4` and `.mkv` only) | – | – | `yuv420p10le` |

The table shows each codec's defaults. `libx264` encodes as the original ReCaVSR does; the
others are set to a quality estimated to be close to it. With an odd output width or height
the default pixel format is 4:4:4; `hevc_nvenc`, `av1_nvenc` and `libsvtav1` cannot write such sizes.

More encoder options:

- `--video-tune`: a tune of the codec, such as `film` or `grain` for `libx264`, `hq` or
  `uhq` for NVENC, `vq` or `psnr` for `libsvtav1` (`--help` lists them). The defaults are
  none for `libx264` and `libx265`, `hq` for NVENC and `vq` for `libsvtav1`.
- `--video-threads`: the thread pool of `libx265`, or the threads of `libx264` and `ffv1`.
- `--x265-params`, `--x264-params`, `--svtav1-params`: more parameters as
  `key=value:key=value`. They override the tune and the few built-in parameters.
- `--nvenc-options="-rc-lookahead 48 -cq 18"`: more FFmpeg options for the NVENC encoders
  (with the equals sign). The tune `uhq` needs at least 4 B-frames (`-bf`).

A test encode before the models load reports options that the encoder does not accept.

`libsvtav1` encodes AV1 on the CPU. It reserves about 2.7 GiB of memory at 1080p and 9.4 GiB
at 4K (3.4 and 12.4 GiB with preset 2), and still holds many frames when the last block is
done: writing them took 13 seconds at 1080p and 40 at 4K with preset 2, 3 and 8 with
preset 6 (32 CPU threads).
`--svtav1-params lp=2` reserves about 60% less, and is slower.

The input's color matrix and range follow its tags; untagged video is read as BT.709 from
720 lines up and as BT.601 below. HDR input is processed as SDR, with a warning.

### Progress and canceling

With `--progress-json`, lines of the form `@@progress {json}` report the events `start`,
`temporary`, `chunk` (one per block) and `done`, and a `cancel` line on stdin stops the run
like Ctrl+C: the temporary file is removed and the exit status is 130.

Input may also be a numbered image directory; use `--fps` to set its playback
rate. See `uv run python inference.py --help` for the full CLI reference.

## License and citation

This fork is distributed under the same Apache License 2.0 as the original ReCaVSR (see
[LICENSE](LICENSE)). Changed and added files say so in their first lines. It is not
affiliated with or endorsed by the ReCaVSR authors. Model weights and demo footage remain
subject to their respective licenses.

If you use ReCaVSR in research, please cite the original paper (see
[Citation](docs/README_ORIGINAL.md#citation)). The acknowledgements of the original are
[there](docs/README_ORIGINAL.md#acknowledgements) too.
