"""Generate CIFAR-10-like images from a trained DDPM checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from src.diffusion import GaussianDiffusion
from src.model import UNet
from src.utils import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="outputs/last.pt")
    parser.add_argument("--num-images", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=str, default="outputs/generated.png")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--no-ema", action="store_true", help="Use raw model weights instead of EMA")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint.get("config", {})
    model = UNet(base_channels=int(config.get("base_channels", 64))).to(device)
    state_key = "ema_model" if (not args.no_ema and "ema_model" in checkpoint) else "model"
    model.load_state_dict(checkpoint[state_key])
    model.eval()
    diffusion = GaussianDiffusion(timesteps=int(config.get("timesteps", 1000))).to(device)

    batches = []
    remaining = args.num_images
    while remaining > 0:
        current_batch = min(args.batch_size, remaining)
        generated = diffusion.sample(model, (current_batch, 3, 32, 32), device)
        batches.append(generated.cpu())
        remaining -= current_batch
    images = torch.cat(batches, dim=0)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_image(((images + 1.0) / 2.0).clamp(0.0, 1.0), output, nrow=8)
    print(f"Saved {len(images)} generated images to {output.resolve()}")


if __name__ == "__main__":
    main()
