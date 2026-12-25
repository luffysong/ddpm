import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# 1. 时间步编码：把标量 t (shape: [B]) 映射成向量 (shape: [B, dim])
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half_dim = self.dim // 2
        emb_scale = math.log(10000) / max(half_dim - 1, 1)
        freqs = torch.exp(torch.arange(half_dim, device=device) * -emb_scale)
        args = t.float()[:, None] * freqs[None, :]
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


# 2. 带时间注入的残差块
class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_ch),
        )

        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        self.shortcut = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_mlp(t_emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.shortcut(x)


# 3. 轻量 U-Net（适配 28x28 输入：28 -> 14 -> 7 -> 14 -> 28）
class SimpleUNet(nn.Module):
    def __init__(self, in_channels: int = 1, base_ch: int = 64, time_dim: int = 128):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.SiLU(),
            nn.Linear(time_dim * 2, time_dim),
        )

        # 下采样
        self.inc = ResBlock(in_channels, base_ch, time_dim)
        self.down1 = nn.Conv2d(
            base_ch, base_ch * 2, kernel_size=4, stride=2, padding=1
        )  # 28 -> 14
        self.enc1 = ResBlock(base_ch * 2, base_ch * 2, time_dim)

        self.down2 = nn.Conv2d(
            base_ch * 2, base_ch * 4, kernel_size=3, stride=2, padding=1
        )  # 14 -> 7
        self.enc2 = ResBlock(base_ch * 4, base_ch * 4, time_dim)

        # 瓶颈层
        self.mid = ResBlock(base_ch * 4, base_ch * 4, time_dim)

        # 上采样 + 跳跃连接
        self.up2 = nn.ConvTranspose2d(
            base_ch * 4, base_ch * 2, kernel_size=3, stride=2, padding=1
        )  # 7 -> 14
        self.dec2 = ResBlock(base_ch * 4, base_ch * 2, time_dim)

        self.up1 = nn.ConvTranspose2d(
            base_ch * 2, base_ch, kernel_size=4, stride=2, padding=1
        )  # 14 -> 28
        self.dec1 = ResBlock(base_ch * 2, base_ch, time_dim)

        self.outc = nn.Sequential(
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
            nn.Conv2d(base_ch, in_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t)

        x1 = self.inc(x, t_emb)  # [B, C, 28, 28]
        x2 = self.enc1(self.down1(x1), t_emb)  # [B, 2C, 14, 14]
        x3 = self.enc2(self.down2(x2), t_emb)  # [B, 4C, 7, 7]

        m = self.mid(x3, t_emb)

        u2 = self.up2(m)
        if u2.shape[-2:] != x2.shape[-2:]:
            u2 = F.interpolate(
                u2, size=x2.shape[-2:], mode="bilinear", align_corners=False
            )
        d2 = self.dec2(torch.cat([u2, x2], dim=1), t_emb)

        u1 = self.up1(d2)
        if u1.shape[-2:] != x1.shape[-2:]:
            u1 = F.interpolate(
                u1, size=x1.shape[-2:], mode="bilinear", align_corners=False
            )
        d1 = self.dec1(torch.cat([u1, x1], dim=1), t_emb)

        return self.outc(d1)


# 4. DDPM 调度器：负责前向加噪、算 Loss、反向采样
class DDPM(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ):
        super().__init__()
        self.model = model
        self.timesteps = timesteps

        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod)
        )
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))

    @staticmethod
    def _extract(coeff: torch.Tensor, t: torch.Tensor, x_shape: tuple) -> torch.Tensor:
        out = coeff.gather(-1, t)
        return out.reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))

    def q_sample(
        self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        return (
            self._extract(self.sqrt_alphas_cumprod, t, x0.shape) * x0
            + self._extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape) * noise
        )

    def compute_loss(self, x0: torch.Tensor) -> torch.Tensor:
        batch_size = x0.shape[0]
        device = x0.device
        t = torch.randint(
            0, self.timesteps, (batch_size,), device=device, dtype=torch.long
        )
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        pred_noise = self.model(x_t, t)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def sample(self, shape: tuple, device: torch.device) -> torch.Tensor:
        x = torch.randn(shape, device=device)
        for step in reversed(range(self.timesteps)):
            t = torch.full((shape[0],), step, device=device, dtype=torch.long)
            pred_noise = self.model(x, t)

            beta_t = self._extract(self.betas, t, x.shape)
            sqrt_one_minus_abar_t = self._extract(
                self.sqrt_one_minus_alphas_cumprod, t, x.shape
            )
            sqrt_recip_alpha_t = self._extract(self.sqrt_recip_alphas, t, x.shape)

            mean = sqrt_recip_alpha_t * (
                x - beta_t / sqrt_one_minus_abar_t * pred_noise
            )
            if step > 0:
                noise = torch.randn_like(x)
                sigma_t = torch.sqrt(beta_t)
                x = mean + sigma_t * noise
            else:
                x = mean
        return x.clamp(-1.0, 1.0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fake_data = False

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x * 2.0 - 1.0),  # [0, 1] -> [-1, 1]
        ]
    )

    if use_fake_data:
        dataset = datasets.FakeData(
            size=2048, image_size=(1, 28, 28), transform=transform
        )
    else:
        try:
            dataset = datasets.MNIST(
                root="./data", train=True, download=True, transform=transform
            )
        except Exception:
            dataset = datasets.FakeData(
                size=2048, image_size=(1, 28, 28), transform=transform
            )

    loader = DataLoader(dataset, batch_size=128, shuffle=True, drop_last=True)

    unet = SimpleUNet(in_channels=1, base_ch=64, time_dim=128)
    ddpm = DDPM(unet, timesteps=1000).to(device)
    optimizer = torch.optim.AdamW(ddpm.parameters(), lr=2e-4)

    epochs = 3
    for epoch in range(1, epochs + 1):
        ddpm.train()
        total_loss = 0.0
        for x0, _ in loader:
            x0 = x0.to(device)
            loss = ddpm.compute_loss(x0)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch}/{epochs} | avg loss: {total_loss / len(loader):.4f}")

    # 采样 16 张新图（值域 [-1, 1]）
    samples = ddpm.sample((16, 1, 28, 28), device=device)
    print(
        "Generated samples shape:",
        samples.shape,
        "range:",
        samples.min().item(),
        samples.max().item(),
    )


if __name__ == "__main__":
    main()
