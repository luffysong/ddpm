"""Optional FID evaluation against the CIFAR-10 test set.

Install extras first: pip install 'torchmetrics[image]' torch-fidelity
Use matching real/fake sample counts when comparing experiments.
"""
from __future__ import annotations

import argparse

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from src.diffusion import GaussianDiffusion
from src.model import UNet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/last.pt")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--num-real", type=int, default=10000)
    parser.add_argument("--num-fake", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
    except ImportError as exc:
        raise SystemExit(
            "FID dependencies are missing. Run: pip install 'torchmetrics[image]' torch-fidelity"
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint.get("config", {})
    model = UNet(base_channels=int(config.get("base_channels", 64))).to(device)
    model.load_state_dict(checkpoint.get("ema_model", checkpoint["model"]))
    model.eval()
    diffusion = GaussianDiffusion(timesteps=int(config.get("timesteps", 1000))).to(device)

    real_dataset = datasets.CIFAR10(
        root=args.data_dir,
        train=False,
        download=True,
        transform=transforms.ToTensor(),
    )
    real_loader = DataLoader(real_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    metric = FrechetInceptionDistance(feature=2048, normalize=False).to(device)

    seen_real = 0
    with torch.no_grad():
        for images, _ in real_loader:
            if seen_real >= args.num_real:
                break
            images = images[: args.num_real - seen_real].to(device)
            metric.update((images * 255).round().to(torch.uint8), real=True)
            seen_real += images.shape[0]

        seen_fake = 0
        while seen_fake < args.num_fake:
            count = min(args.batch_size, args.num_fake - seen_fake)
            fake = diffusion.sample(model, (count, 3, 32, 32), device, show_progress=True)
            fake_uint8 = (((fake.clamp(-1, 1) + 1) * 127.5).round()).to(torch.uint8)
            metric.update(fake_uint8, real=False)
            seen_fake += count

    print(f"FID ({seen_real} real vs {seen_fake} generated): {metric.compute().item():.4f}")


if __name__ == "__main__":
    main()
