"""Train a DDPM on CIFAR-10.

Example:
    python train.py --epochs 100 --batch-size 128 --amp
"""
from __future__ import annotations

import argparse
import csv
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from tqdm.auto import tqdm

from src.data import make_cifar10_loader
from src.diffusion import GaussianDiffusion
from src.model import UNet
from src.utils import create_ema_model, save_checkpoint, save_grid, set_seed, update_ema


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a CIFAR-10 DDPM")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--sample-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", help="Enable CUDA mixed precision")
    parser.add_argument("--resume", type=str, default="", help="Checkpoint path to resume from")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    print(f"Device: {device} | AMP: {use_amp}")

    loader = make_cifar10_loader(
        root=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train=True,
        augment=True,
    )
    model = UNet(base_channels=args.base_channels).to(device)
    ema_model = create_ema_model(model).to(device)
    diffusion = GaussianDiffusion(timesteps=args.timesteps).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    global_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        ema_model.load_state_dict(checkpoint["ema_model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if use_amp and checkpoint.get("scaler") is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint.get("global_step", 0))
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train_log.csv"
    if not log_path.exists() or start_epoch == 0:
        with log_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoch", "global_step", "mean_mse_loss"])

    config = vars(args).copy()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        running_loss = 0.0
        progress = tqdm(loader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for images, _labels in progress:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            optimizer.zero_grad(set_to_none=True)

            amp_context = torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp else nullcontext()
            with amp_context:
                loss = diffusion.training_loss(model, images)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            update_ema(ema_model, model, decay=args.ema_decay)

            running_loss += float(loss.detach().item())
            global_step += 1
            progress.set_postfix(loss=f"{loss.item():.4f}")

        mean_loss = running_loss / max(len(loader), 1)
        print(f"Epoch {epoch + 1}: mean noise-prediction MSE = {mean_loss:.6f}")
        with log_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch + 1, global_step, mean_loss])

        if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs:
            save_checkpoint(
                output_dir / "last.pt", model, ema_model, optimizer,
                epoch, global_step, config, scaler=scaler,
            )

        if args.sample_every > 0 and (epoch + 1) % args.sample_every == 0:
            ema_model.eval()
            samples = diffusion.sample(ema_model, (16, 3, 32, 32), device, show_progress=False)
            save_grid(samples, output_dir / f"samples_epoch_{epoch + 1:04d}.png", nrow=4)

    print(f"Training finished. Checkpoints and logs are in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
