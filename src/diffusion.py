"""Gaussian forward process, DDPM training objective and ancestral sampler."""
from __future__ import annotations

import torch
from torch import nn


class GaussianDiffusion(nn.Module):
    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
    ):
        super().__init__()
        if timesteps < 2:
            raise ValueError("timesteps must be >= 2")
        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]], dim=0)

        self.timesteps = timesteps
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance.clamp(min=1e-20))
        self.register_buffer(
            "posterior_mean_coef1",
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod),
        )

    @staticmethod
    def _extract(values: torch.Tensor, timesteps: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
        """Gather one scalar per batch item and reshape for image broadcasting."""
        batch_size = timesteps.shape[0]
        return values.gather(0, timesteps).reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    def q_sample(
        self,
        x_start: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample x_t directly from x_0 using the closed-form forward equation."""
        if noise is None:
            noise = torch.randn_like(x_start)
        signal = self._extract(self.sqrt_alphas_cumprod, timesteps, x_start.shape)
        noise_scale = self._extract(self.sqrt_one_minus_alphas_cumprod, timesteps, x_start.shape)
        return signal * x_start + noise_scale * noise, noise

    def training_loss(self, model: nn.Module, x_start: torch.Tensor) -> torch.Tensor:
        """Simplified DDPM objective: predict the Gaussian noise added to x_0."""
        batch_size = x_start.shape[0]
        timesteps = torch.randint(0, self.timesteps, (batch_size,), device=x_start.device, dtype=torch.long)
        noisy_images, noise = self.q_sample(x_start, timesteps)
        predicted_noise = model(noisy_images, timesteps)
        return torch.nn.functional.mse_loss(predicted_noise, noise)

    @torch.no_grad()
    def p_sample(self, model: nn.Module, x_t: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """One reverse step: sample x_{t-1} from the model's Gaussian posterior."""
        predicted_noise = model(x_t, timesteps)
        beta_t = self._extract(self.betas, timesteps, x_t.shape)
        sqrt_one_minus_alpha_bar = self._extract(
            self.sqrt_one_minus_alphas_cumprod, timesteps, x_t.shape
        )
        sqrt_recip_alpha = self._extract(self.sqrt_recip_alphas, timesteps, x_t.shape)

        # DDPM mean, expressed in epsilon-prediction parameterization.
        model_mean = sqrt_recip_alpha * (
            x_t - beta_t * predicted_noise / sqrt_one_minus_alpha_bar
        )
        posterior_variance = self._extract(self.posterior_variance, timesteps, x_t.shape)
        noise = torch.randn_like(x_t)
        nonzero_mask = (timesteps != 0).float().reshape(x_t.shape[0], *((1,) * (x_t.ndim - 1)))
        return model_mean + nonzero_mask * torch.sqrt(posterior_variance) * noise

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        shape: tuple[int, int, int, int],
        device: torch.device | str,
        show_progress: bool = True,
    ) -> torch.Tensor:
        """Generate images by running the full ancestral DDPM reverse chain."""
        model.eval()
        image = torch.randn(shape, device=device)
        iterator = range(self.timesteps - 1, -1, -1)
        if show_progress:
            try:
                from tqdm.auto import tqdm
                iterator = tqdm(iterator, total=self.timesteps, desc="DDPM sampling")
            except ImportError:
                pass
        for step in iterator:
            t = torch.full((shape[0],), step, device=device, dtype=torch.long)
            image = self.p_sample(model, image, t)
        return image.clamp(-1.0, 1.0)
