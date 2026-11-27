"""Generate images locally with FLUX 3 Image Klein and its prompt upsampler, using MLX."""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_UPSAMPLER_DIR = PROJECT_DIR / "models" / "pup-8bit"
DEFAULT_IMAGE_MODEL_DIR = PROJECT_DIR / "models" / "klein-q8"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs"

# Decoding settings from the upsampler model card: greedy, thinking off,
# presence penalty 1.5 for text-to-image, at most 3584 new tokens.
UPSAMPLER_MAX_TOKENS = 3584
UPSAMPLER_PRESENCE_PENALTY = 1.5


class GeneratedTokenPresencePenalty:
    """Subtract a fixed penalty from every token the model has already generated.

    The model card counts only generated tokens, as vLLM does. The built-in
    mlx-vlm penalty also counts the prompt and only looks at the last 20 tokens.
    """

    def __init__(self, penalty: float):
        self.penalty = penalty
        self.prompt_length = None

    def __call__(self, tokens, logits):
        import mlx.core as mx

        # The first call receives only the prompt tokens.
        if self.prompt_length is None:
            self.prompt_length = len(tokens)
        generated = tokens[self.prompt_length:]
        if len(generated) == 0:
            return logits
        vocab_size = logits.shape[-1]
        seen = mx.zeros((vocab_size,), dtype=logits.dtype).at[generated].maximum(1)
        return logits - self.penalty * seen


def upsample_prompt(upsampler_dir: Path, request: str) -> str:
    """Turn a short request into the full scene caption that the image model expects."""
    import mlx.core as mx
    from mlx_vlm import generate, load

    print(f"Loading prompt upsampler from {upsampler_dir} ...", flush=True)
    model, processor = load(str(upsampler_dir))
    system_prompts = json.loads((upsampler_dir / "system_prompts.json").read_text())

    messages = [
        {"role": "system", "content": system_prompts["t2i"]},
        {"role": "user", "content": request},
    ]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )

    print("Writing the full caption ...", flush=True)
    result = generate(
        model,
        processor,
        prompt,
        max_tokens=UPSAMPLER_MAX_TOKENS,
        temperature=0.0,
        logits_processors=[GeneratedTokenPresencePenalty(UPSAMPLER_PRESENCE_PENALTY)],
    )
    print(
        f"[caption: {result.generation_tokens} tokens at {result.generation_tps:.1f} tok/s, "
        f"peak memory: {result.peak_memory:.1f} GB]",
        flush=True,
    )

    # Free the upsampler before the image model loads.
    del model, processor
    mx.clear_cache()
    return result.text.strip()


def generate_image(image_model_dir: Path, caption: str, output: Path, args) -> None:
    """Run the mflux command-line tool installed in this project's environment."""
    mflux_command = Path(sys.executable).parent / "mflux-generate-flux3"
    command = [
        str(mflux_command),
        "--model", str(image_model_dir),
        "--base-model", "flux3-image-klein",
        "--prompt", caption,
        "--width", str(args.width),
        "--height", str(args.height),
        "--output", str(output),
    ]
    if args.seed is not None:
        command += ["--seed", str(args.seed)]
    subprocess.run(command, check=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate an image with FLUX 3 Image Klein and its prompt upsampler (MLX)."
    )
    parser.add_argument("prompt", help="short description of the image")
    parser.add_argument("--no-upsample", action="store_true",
                        help="skip the upsampler; use only when the prompt is already a full caption")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path,
                        help="image path (default: outputs/<timestamp>.png)")
    parser.add_argument("--upsampler-dir", type=Path, default=DEFAULT_UPSAMPLER_DIR)
    parser.add_argument("--image-model-dir", type=Path, default=DEFAULT_IMAGE_MODEL_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    if not (args.image_model_dir / "manifest.json").is_file():
        sys.exit(f"Image model not found at {args.image_model_dir}. See README.md to download it.")
    if not args.no_upsample and not (args.upsampler_dir / "config.json").is_file():
        sys.exit(f"Prompt upsampler not found at {args.upsampler_dir}. See README.md to download it.")

    output = args.output or DEFAULT_OUTPUT_DIR / f"{datetime.now():%Y%m%d-%H%M%S}.png"
    output.parent.mkdir(parents=True, exist_ok=True)

    if args.no_upsample:
        caption = args.prompt
    else:
        caption = upsample_prompt(args.upsampler_dir, args.prompt)
        print(f"\nCaption:\n{caption}\n", flush=True)
        output.with_suffix(".txt").write_text(caption + "\n")

    generate_image(args.image_model_dir, caption, output, args)
    print(f"Saved {output}")
