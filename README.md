<h1 align="center">ReCaVSR: One-Step Streaming Diffusion Video Super-Resolution<br>with Recycled Latents and Learned Cache Routing</h1>

<p align="center">Xijun Wang · Xin Li · Suhang Yao · Zirui Lang · Bingchen Li · Zhibo Chen</p>

<p align="center">University of Science and Technology of China</p>

<p align="center">
  <a href="https://kopperx.github.io/ReCaVSR/">Project Page</a> ·
  <a href="https://arxiv.org/abs/2609.37831">Paper</a> ·
  <a href="https://huggingface.co/kopper/ReCaVSR">Pretrained Models</a> ·
  <a href="https://github.com/kopperx/ReCaVSR">Code</a>
</p>

ReCaVSR is a one-step streaming video super-resolution method built on Wan2.2. It
reuses previously generated super-resolution latents, assigns different temporal
cache scopes to transformer layers, and decodes with a low-resolution-conditioned
FlashDecoder. This repository provides the inference code and links to pretrained
weights.

> **This is a modified fork** of [kopperx/ReCaVSR](https://github.com/kopperx/ReCaVSR)
> (Apache License 2.0). It streams its input and output, runs 4K output on a 16 GB GPU,
> offers INT8 inference and more video codecs, handles color matrices and ranges, and reports progress to
> other programs. The model and its weights are unchanged. Changed and added files say so
> in their first lines.

## Visual Results

| Low-resolution input | ReCaVSR output (4×) |
| :---: | :---: |
| https://github.com/user-attachments/assets/e78d3868-b06e-4a57-b025-fac737351230 | https://github.com/user-attachments/assets/da6ef150-e0ce-4f4d-bbd5-afb0858c588f |


## Quick Start

**Requirements:** Linux x86-64 or Windows, Python 3.11–3.13, an NVIDIA GPU, and a CUDA
13.2-compatible driver (this fork was tested on Windows only). Install [uv](https://docs.astral.sh/uv/getting-started/installation/)
before running these commands.

1. Clone the repository and install the locked dependencies:

   ```bash
   git clone https://github.com/kopperx/ReCaVSR.git
   cd ReCaVSR
   uv sync --locked
   ```

2. Download the default model weights into `checkpoints/`:

   ```bash
   uvx hf download kopper/ReCaVSR \
     transformer.safetensors prompt.safetensors flashdecoder.safetensors \
     --local-dir checkpoints
   ```

3. Run a 31-frame preview:

   ```bash
   uv run python inference.py \
     --input assets/demo/input.mp4 \
     --output outputs/demo_preview_x4.mp4 \
     --scale 4 \
     --frames 31
   ```

Long videos are compiled by default, which makes the first run at an output size take
minutes longer. `--no-compile-blocks --no-compile-decoder` turns that off. To
process the full demo, omit `--frames` and choose a new `--output` path; the
script does not overwrite existing results.

## Pretrained Models

The [Hugging Face repository](https://huggingface.co/kopper/ReCaVSR) hosts the
weights. The matching JSON configuration files are already in `checkpoints/`.

| Weight file | Role | Needed for |
| --- | --- | --- |
| `transformer.safetensors` | Merged diffusion transformer | All runs |
| `prompt.safetensors` | Prompt embedding | All runs |
| `flashdecoder.safetensors` | Low-resolution-conditioned decoder | Default decoder |
| `vae.safetensors` | Original Wan decoder | Optional `--decoder wan` |

The transformer checkpoint is already merged; no adapter conversion is needed.
If you use a different `--model-dir`, copy `model_config.json`, `vae_config.json`,
and `flashdecoder_config.json` into it as well.

For the optional Wan decoder, download its weight and pass `--decoder wan` to
the inference command:

```bash
uvx hf download kopper/ReCaVSR vae.safetensors --local-dir checkpoints
```

## Inference Options

- `--scale 2` or `--scale 1.5` changes the spatial upscaling factor.
- `--height 1080` or `--height 2160` sets the output height instead. The width follows the
  input's display aspect ratio, also for videos whose pixels are not square (DVDs).
- `--device cuda:1` selects a different GPU.
- `--color-fix wavelet` or `--color-fix adain` enables color correction.
- `--model-dir /path/to/checkpoints` selects another model directory.
- `--frames 31` limits the run to a short preview.
- `--dit-linear int8 --dit-attention int8` compute the transformer's linear layers and
  self-attention in INT8: about 40% less time per block at 1080p and 30% at 4K, and about
  3 GiB less GPU memory at 1080p. The output changes slightly (39–46 dB PSNR against the
  default on three clips; against the ground truth, PSNR fell by at most 0.05 dB). They
  turn compilation off, so the first block also starts sooner.
- `--compile-blocks` and `--compile-decoder` (or `--no-...`) turn `torch.compile` on or off.
  By default it is used where it makes the whole run shorter: it starts about 35 seconds
  later and then runs 10–15% faster, which pays from about 3,300 frames at 1080p and 470 at
  4K. Without it, the output is the same on every run; compiled runs differ slightly from
  each other.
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
| `av1_nvenc` | `p5` | CQ 26 | `yuv420p10le` |
| `libsvtav1` (`.mp4` and `.mkv` only) | `6` (0–13, 0 is the slowest) | CRF 25 (0–63, whole numbers) | `yuv420p10le` |
| `ffv1` (lossless, `.mkv` only) | – | – | `yuv420p10le` |

The table shows each codec's defaults. `libx264` encodes as the original ReCaVSR does; the
others are set to a quality estimated to be close to it. With an odd output width or height the default
pixel format is 4:4:4; `hevc_nvenc`, `av1_nvenc` and `libsvtav1` cannot write such sizes.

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

`libsvtav1` encodes AV1 on the CPU. It reserves about 3.5 GiB of memory at 1080p and 12 GiB
at 4K, and still holds many frames when the last block is done: writing them took 13
seconds at 1080p and 40 at 4K with preset 2, 3 and 8 with preset 6 (32 CPU threads).
`--svtav1-params lp=2` reserves about 60% less, and is slower.

The input's color matrix and range follow its tags; untagged video is read as BT.709 from
720 lines up and as BT.601 below. HDR input is processed as SDR, with a warning.

### Progress and canceling

With `--progress-json`, lines of the form `@@progress {json}` report the events `start`,
`temporary`, `chunk` (one per block) and `done`, and a `cancel` line on stdin stops the run
like Ctrl+C: the temporary file is removed and the exit status is 130.

Input may also be a numbered image directory; use `--fps` to set its playback
rate. See `uv run python inference.py --help` for the full CLI reference.

## Method at a Glance

1. **Recycled latents:** predictions from earlier blocks provide local temporal
   context to later blocks.
2. **Layer-wise cache routing:** transformer layers use different history scopes
   under a fixed cache budget.
3. **LR-conditioned FlashDecoder:** low-resolution observations help decode the
   generated latents efficiently.

For the architecture and experiments, see the [paper](https://arxiv.org/abs/2609.37831).

## Scope and Limitations

- The runtime requires a CUDA GPU and uses one GPU per inference process.
- Reading, inference and writing are all streaming, so memory use does not grow with the
  length of the video.
- 960x540 to 3840x2160 runs on a 16 GB GPU. It takes about 17 GiB of RAM, and on Windows
  about 40 GiB of free virtual memory (RAM and page file), which also counts GPU memory.
- Output preserves the input frame count but does not contain audio.
- The script writes a video and a JSON run report, and refuses to overwrite
  either existing output.

## Citation

If ReCaVSR is useful in your research, please cite the paper:

```bibtex
@misc{wang2026recavsronestepstreamingdiffusion,
  title={ReCaVSR: One-Step Streaming Diffusion Video Super-Resolution with Recycled Latents and Learned Cache Routing},
  author={Xijun Wang and Xin Li and Suhang Yao and Zirui Lang and Bingchen Li and Zhibo Chen},
  year={2026},
  eprint={2609.37831},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2609.37831}
}
```

## Acknowledgements

This project builds on Wan and Hugging Face Diffusers. Color correction follows
[StableSR](https://github.com/IceClear/StableSR).

## License

The code is released under the [Apache License 2.0](LICENSE). Model weights and
demo footage remain subject to their respective licenses.
