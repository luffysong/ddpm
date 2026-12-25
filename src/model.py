"""Time-conditioned U-Net used by the CIFAR-10 DDPM project."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10_000) -> torch.Tensor:
    """Create sinusoidal timestep embeddings (shape: [B, dim])."""
    half = dim // 2
    if half == 0:
        return timesteps.float().unsqueeze(1)

    frequencies = torch.exp(
        -math.log(max_period)
        * torch.arange(half, device=timesteps.device, dtype=torch.float32)
        / max(half, 1)
    )
    angles = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)
    embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
    if dim % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class ResBlock(nn.Module):
    """Residual block with an additive time embedding."""

    def __init__(self, in_channels: int, out_channels: int, time_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        time_bias = self.time_proj(F.silu(time_embedding)).unsqueeze(-1).unsqueeze(-1)
        h = h + time_bias
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """Spatial self-attention; used at the 8x8 feature-map resolution."""

    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        residual = x
        qkv = self.qkv(self.norm(x))
        qkv = qkv.reshape(batch, 3, self.num_heads, self.head_dim, height * width)
        q, k, v = qkv.unbind(dim=1)

        # [B, heads, N, N], where N = H * W.
        attention = torch.einsum("bhdi,bhdj->bhij", q, k) * (self.head_dim ** -0.5)
        attention = attention.softmax(dim=-1)
        attended = torch.einsum("bhij,bhdj->bhdi", attention, v)
        attended = attended.reshape(batch, channels, height, width)
        return residual + self.proj(attended)


class UNet(nn.Module):
    """A compact U-Net for 3x32x32 images and integer diffusion timesteps."""

    def __init__(self, in_channels: int = 3, out_channels: int = 3, base_channels: int = 64):
        super().__init__()
        if base_channels % 8 != 0:
            raise ValueError("base_channels must be divisible by 8")

        time_dim = base_channels * 4
        self.time_mlp = nn.Sequential(
            nn.Linear(base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.input_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        # 32x32 stage.
        self.down0_block1 = ResBlock(base_channels, base_channels, time_dim)
        self.down0_block2 = ResBlock(base_channels, base_channels, time_dim)

        # 16x16 stage.
        self.down1 = nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1)
        self.down1_block1 = ResBlock(base_channels * 2, base_channels * 2, time_dim)
        self.down1_block2 = ResBlock(base_channels * 2, base_channels * 2, time_dim)

        # 8x8 bottleneck stage.
        self.down2 = nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=4, stride=2, padding=1)
        self.mid_block1 = ResBlock(base_channels * 4, base_channels * 4, time_dim)
        self.mid_attention = AttentionBlock(base_channels * 4, num_heads=4)
        self.mid_block2 = ResBlock(base_channels * 4, base_channels * 4, time_dim)

        # Upsampling stages with skip connections.
        self.up1_conv = nn.Conv2d(base_channels * 4, base_channels * 2, kernel_size=3, padding=1)
        self.up1_block1 = ResBlock(base_channels * 4, base_channels * 2, time_dim)
        self.up1_block2 = ResBlock(base_channels * 2, base_channels * 2, time_dim)

        self.up0_conv = nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1)
        self.up0_block1 = ResBlock(base_channels * 2, base_channels, time_dim)
        self.up0_block2 = ResBlock(base_channels, base_channels, time_dim)

        self.output_norm = nn.GroupNorm(8, base_channels)
        self.output_conv = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        time_embedding = timestep_embedding(timesteps, self.time_mlp[0].in_features)
        time_embedding = self.time_mlp(time_embedding)

        x0 = self.input_conv(x)
        x0 = self.down0_block1(x0, time_embedding)
        x0 = self.down0_block2(x0, time_embedding)

        x1 = self.down1(x0)
        x1 = self.down1_block1(x1, time_embedding)
        x1 = self.down1_block2(x1, time_embedding)

        x2 = self.down2(x1)
        x2 = self.mid_block1(x2, time_embedding)
        x2 = self.mid_attention(x2)
        x2 = self.mid_block2(x2, time_embedding)

        x = F.interpolate(x2, size=x1.shape[-2:], mode="nearest")
        x = self.up1_conv(x)
        x = torch.cat([x, x1], dim=1)
        x = self.up1_block1(x, time_embedding)
        x = self.up1_block2(x, time_embedding)

        x = F.interpolate(x, size=x0.shape[-2:], mode="nearest")
        x = self.up0_conv(x)
        x = torch.cat([x, x0], dim=1)
        x = self.up0_block1(x, time_embedding)
        x = self.up0_block2(x, time_embedding)

        return self.output_conv(F.silu(self.output_norm(x)))
