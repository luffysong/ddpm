import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image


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


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.1):
        super().__init__()
        num_groups_in = min(8, in_ch)
        num_groups_out = min(8, out_ch)
        while in_ch % num_groups_in != 0:
            num_groups_in -= 1
        while out_ch % num_groups_out != 0:
            num_groups_out -= 1

        self.norm1 = nn.GroupNorm(num_groups_in, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_ch),
        )

        self.norm2 = nn.GroupNorm(num_groups_out, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        self.shortcut = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_mlp(t_emb)[:, :, None, None]
        h = self.dropout(F.silu(self.norm2(h)))
        h = self.conv2(h)
        return h + self.shortcut(x)


class SelfAttention2d(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        num_groups = min(8, channels)
        while channels % num_groups != 0:
            num_groups -= 1
        self.norm = nn.GroupNorm(num_groups, channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels, num_heads=num_heads, batch_first=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        residual = x
        x_flat = self.norm(x).flatten(2).transpose(1, 2)  # [B, H*W, C]
        attn_out, _ = self.attn(x_flat, x_flat, x_flat, need_weights=False)
        attn_out = attn_out.transpose(1, 2).reshape(b, c, h, w)
        return residual + attn_out


class CifarUNet(nn.Module):
    """适配 3x32x32 的 U-Net：32 -> 16 -> 8 -> 16 -> 32"""

    def __init__(self, in_channels: int = 3, base_ch: int = 128, time_dim: int = 256):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )

        # 下采样
        self.inc = ResBlock(in_channels, base_ch, time_dim)
        self.down1 = nn.Conv2d(
            base_ch, base_ch * 2, kernel_size=4, stride=2, padding=1
        )  # 32 -> 16
        self.enc1 = ResBlock(base_ch * 2, base_ch * 2, time_dim)
        self.attn1 = SelfAttention2d(base_ch * 2, num_heads=4)

        self.down2 = nn.Conv2d(
            base_ch * 2, base_ch * 2, kernel_size=4, stride=2, padding=1
        )  # 16 -> 8
        self.enc2 = ResBlock(base_ch * 2, base_ch * 2, time_dim)

        # 瓶颈层
        self.mid1 = ResBlock(base_ch * 2, base_ch * 2, time_dim)
        self.mid_attn = SelfAttention2d(base_ch * 2, num_heads=4)
        self.mid2 = ResBlock(base_ch * 2, base_ch * 2, time_dim)

        # 上采样 + 跳跃连接
        self.up2 = nn.ConvTranspose2d(
            base_ch * 2, base_ch * 2, kernel_size=4, stride=2, padding=1
        )  # 8 -> 16
        self.dec2 = ResBlock(base_ch * 4, base_ch * 2, time_dim)
        self.attn2 = SelfAttention2d(base_ch * 2, num_heads=4)

        self.up1 = nn.ConvTranspose2d(
            base_ch * 2, base_ch, kernel_size=4, stride=2, padding=1
        )  # 16 -> 32
        self.dec1 = ResBlock(base_ch * 2, base_ch, time_dim)

        self.outc = nn.Sequential(
            nn.GroupNorm(8, base_ch),
            nn.SiLU(),
            nn.Conv2d(base_ch, in_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t)

        x1 = self.inc(x, t_emb)  # [B, 128, 32, 32]
        x2 = self.attn1(self.enc1(self.down1(x1), t_emb))  # [B, 256, 16, 16]
        x3 = self.enc2(self.down2(x2), t_emb)  # [B, 256, 8, 8]

        m = self.mid1(x3, t_emb)
        m = self.mid_attn(m)
        m = self.mid2(m, t_emb)

        u2 = self.up2(m)  # [B, 256, 16, 16]
        d2 = self.attn2(self.dec2(torch.cat([u2, x2], dim=1), t_emb))

        u1 = self.up1(d2)  # [B, 128, 32, 32]
        d1 = self.dec1(torch.cat([u1, x1], dim=1), t_emb)

        return self.outc(d1)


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
        was_training = self.model.training
        self.model.eval()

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

        self.model.train(was_training)
        return x.clamp(-1.0, 1.0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x * 2.0 - 1.0),  # [0, 1] -> [-1, 1]
        ]
    )

    dataset = datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=True,
        drop_last=True,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
    )

    unet = CifarUNet(in_channels=3, base_ch=128, time_dim=256)
    ddpm = DDPM(unet, timesteps=1000).to(device)
    optimizer = torch.optim.AdamW(ddpm.parameters(), lr=2e-4)

    epochs = 50  # CIFAR-10 想要出像样的物体轮廓，通常需要几十到上百个 epoch
    for epoch in range(1, epochs + 1):
        ddpm.train()
        total_loss = 0.0
        for x0, _ in loader:
            x0 = x0.to(device, non_blocking=True)
            loss = ddpm.compute_loss(x0)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddpm.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch}/{epochs} | avg loss: {avg_loss:.4f}")

        if epoch % 10 == 0 or epoch == epochs:
            samples = ddpm.sample((64, 3, 32, 32), device=device)
            save_image(
                samples,
                f"cifar10_samples_ep{epoch:03d}.png",
                nrow=8,
                normalize=True,
                value_range=(-1, 1),
            )
            print(f"Saved cifar10_samples_ep{epoch:03d}.png")


if __name__ == "__main__":
    main()
