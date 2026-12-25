"""Optional FID evaluation against the CIFAR-10 test set.

Install extras first: pip install 'torchmetrics[image]' torch-fidelity
Use matching real/fake sample counts when comparing experiments.
"""
from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.diffusion import GaussianDiffusion
from src.model import UNet

# 将 CUDA 线性代数后端切换为 MAGMA
#torch.backends.cuda.preferred_linalg_library("magma")


@torch.no_grad()
def compute_fid_cpu(metric):
    """
    将 TorchMetrics FID 累积的统计量复制到 CPU，
    在 CPU 上执行最终的 FID 矩阵计算。

    特征提取仍然可以在 GPU 上完成。
    """

    # 获取样本数量
    n_real = int(metric.real_features_num_samples.item())

    n_fake = int(metric.fake_features_num_samples.item())

    if n_real < 2 or n_fake < 2:
        raise ValueError("FID requires at least 2 real and 2 fake samples")

    # 将统计量转移到 CPU，统一使用 float64
    real_sum = metric.real_features_sum.detach().cpu().double()
    fake_sum = metric.fake_features_sum.detach().cpu().double()

    real_cov_sum = metric.real_features_cov_sum.detach().cpu().double()

    fake_cov_sum = metric.fake_features_cov_sum.detach().cpu().double()

    # 计算均值
    mu_real = real_sum / n_real
    mu_fake = fake_sum / n_fake

    # 计算协方差矩阵
    sigma_real = (real_cov_sum - n_real * torch.outer(mu_real, mu_real)) / (n_real - 1)

    sigma_fake = (fake_cov_sum - n_fake * torch.outer(mu_fake, mu_fake)) / (n_fake - 1)

    # 消除浮点误差导致的微小非对称
    sigma_real = 0.5 * (sigma_real + sigma_real.T)

    sigma_fake = 0.5 * (sigma_fake + sigma_fake.T)

    # 检查数值是否正常
    if not torch.isfinite(sigma_real).all():
        raise RuntimeError("Real covariance contains NaN or Inf")

    if not torch.isfinite(sigma_fake).all():
        raise RuntimeError("Fake covariance contains NaN or Inf")

    # FID 第一项：均值差异
    diff = mu_real - mu_fake

    term1 = torch.dot(diff, diff)

    # FID 第二项：协方差矩阵的迹
    term2 = torch.trace(sigma_real) + torch.trace(sigma_fake)

    # FID 第三项：矩阵乘积的特征值
    eigenvalues = torch.linalg.eigvals(sigma_real @ sigma_fake)

    term3 = torch.sqrt(eigenvalues).real.sum()

    fid = term1 + term2 - 2 * term3

    return fid.item()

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

    #print(f"FID ({seen_real} real vs {seen_fake} generated): {metric.compute().item():.4f}")
    fid = compute_fid_cpu(metric)
    print(f"FID ({seen_real} real vs {seen_fake} generated): {fid:.4f}")


if __name__ == "__main__":
    main()
