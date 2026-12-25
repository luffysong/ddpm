import torch

from src.diffusion import GaussianDiffusion
from src.model import UNet


def test_unet_output_shape():
    model = UNet(base_channels=32)
    x = torch.randn(2, 3, 32, 32)
    t = torch.randint(0, 1000, (2,))
    output = model(x, t)
    assert output.shape == x.shape


def test_q_sample_shape_and_finiteness():
    diffusion = GaussianDiffusion(timesteps=20)
    x0 = torch.randn(4, 3, 32, 32)
    t = torch.tensor([0, 3, 10, 19])
    xt, noise = diffusion.q_sample(x0, t)
    assert xt.shape == x0.shape
    assert noise.shape == x0.shape
    assert torch.isfinite(xt).all()


def test_training_loss_is_finite():
    model = UNet(base_channels=32)
    diffusion = GaussianDiffusion(timesteps=20)
    x = torch.randn(2, 3, 32, 32)
    loss = diffusion.training_loss(model, x)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_short_reverse_sampler_returns_valid_range():
    model = UNet(base_channels=32)
    diffusion = GaussianDiffusion(timesteps=4)
    samples = diffusion.sample(model, (2, 3, 32, 32), device="cpu", show_progress=False)
    assert samples.shape == (2, 3, 32, 32)
    assert torch.isfinite(samples).all()
    assert samples.min() >= -1.0
    assert samples.max() <= 1.0
