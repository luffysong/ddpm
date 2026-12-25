"""Visualize the forward noising process on one fixed CIFAR-10 image."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torchvision import datasets, transforms
from torchvision.utils import save_image

from src.diffusion import GaussianDiffusion


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default="outputs/forward_process.png")
    parser.add_argument("--index", type=int, default=8)
    args = parser.parse_args()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    dataset = datasets.CIFAR10(root=args.data_dir, train=True, download=True, transform=transform)
    x0, label = dataset[args.index]
    x0 = x0.unsqueeze(0)
    diffusion = GaussianDiffusion(timesteps=1000)
    fixed_noise = torch.randn_like(x0)
    selected_steps = [0, 50, 100, 250, 500, 750, 999]
    images = [x0.squeeze(0)]
    for step in selected_steps:
        t = torch.tensor([step], dtype=torch.long)
        xt, _ = diffusion.q_sample(x0, t, noise=fixed_noise)
        images.append(xt.squeeze(0))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_image(torch.stack(images), output, nrow=len(images), normalize=True, value_range=(-1, 1))
    print(f"CIFAR-10 label={label}; saved forward process to {output.resolve()}")


if __name__ == "__main__":
    main()
