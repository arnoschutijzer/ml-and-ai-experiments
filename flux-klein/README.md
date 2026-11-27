# flux-klein

Generates images locally on Apple Silicon with FLUX 3 Image Klein. One command runs two models in a row:

1. The 8-bit prompt upsampler (about 10 GB) turns a short request into a full scene caption. [MLX pack](https://huggingface.co/mlx-community/flux-3-image-klein-pup-8bit)
2. The 8-bit image model (about 10 GB, run through [mflux](https://github.com/filipstrand/mflux)) draws the caption. [MLX pack](https://huggingface.co/mflux-community/flux-3-image-klein-mflux-q8)

The upsampler is released under Apache-2.0. The image model is released under the [FLUX Kommunity License](https://huggingface.co/black-forest-labs/flux-3-image-klein).

## Setup and generate

Run these commands from this directory.

```sh
uv run hf download mlx-community/flux-3-image-klein-pup-8bit --local-dir models/pup-8bit
uv run hf download mflux-community/flux-3-image-klein-mflux-q8 --local-dir models/klein-q8
uv run flux-klein "a man walking with his dog, afternoon sun"
```

The image goes to `outputs/<timestamp>.png`, and the caption goes next to it as a `.txt` file. Use `--output PATH`, `--width N`, `--height N`, or `--seed N` to change the result. Use `--no-upsample` only when the prompt is already a full caption.
