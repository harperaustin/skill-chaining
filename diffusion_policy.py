"""A conditional PyTorch DDPM for Skill A or B action chunks."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SkillADiffusion(nn.Module):
    def __init__(self, observation_horizon: int = 2, prediction_horizon: int = 16,
                 hidden: int = 256, diffusion_steps: int = 50, action_dim: int = 3,
                 observation_dim: int = 11):
        super().__init__()
        self.observation_horizon = observation_horizon
        self.prediction_horizon = prediction_horizon
        self.diffusion_steps = diffusion_steps
        self.observation_dim = observation_dim
        if action_dim not in (2, 3):
            raise ValueError("action_dim must be 2 (transport) or 3 (full skill)")
        self.action_dim = action_dim
        input_size = observation_horizon * observation_dim + prediction_horizon * action_dim + 16
        self.denoiser = nn.Sequential(
            nn.Linear(input_size, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, prediction_horizon * action_dim),
        )
        # A cosine schedule reaches nearly pure noise at the final step.
        # The earlier short linear schedule left too much data signal at T,
        # so sampling from pure Gaussian noise mismatched training.
        times = torch.linspace(0, diffusion_steps, diffusion_steps + 1)
        cumulative = torch.cos(((times / diffusion_steps + 0.008) / 1.008)
                               * math.pi / 2).square()
        cumulative = cumulative / cumulative[0]
        betas = (1 - cumulative[1:] / cumulative[:-1]).clamp(1e-5, 0.999)
        alphas = 1.0 - betas
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", torch.cumprod(alphas, dim=0))

    def predict_noise(self, noisy_actions: torch.Tensor, observations: torch.Tensor,
                      timesteps: torch.Tensor) -> torch.Tensor:
        batch = noisy_actions.shape[0]
        frequencies = torch.arange(8, device=noisy_actions.device, dtype=torch.float32)
        angles = (timesteps.float()[:, None] / max(1, self.diffusion_steps - 1)
                  * (2.0 * math.pi) * (2.0 ** frequencies[None, :]))
        time_embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
        inputs = torch.cat((noisy_actions.reshape(batch, -1),
                            observations.reshape(batch, -1), time_embedding), dim=-1)
        return self.denoiser(inputs).reshape(batch, self.prediction_horizon, self.action_dim)

    def loss(self, observations: torch.Tensor, clean_actions: torch.Tensor,
             action_mask: torch.Tensor) -> torch.Tensor:
        batch = clean_actions.shape[0]
        timesteps = torch.randint(self.diffusion_steps, (batch,), device=clean_actions.device)
        noise = torch.randn_like(clean_actions)
        alpha_bar = self.alpha_bars[timesteps, None, None]
        noisy_actions = alpha_bar.sqrt() * clean_actions + (1 - alpha_bar).sqrt() * noise
        squared_error = F.mse_loss(
            self.predict_noise(noisy_actions, observations, timesteps), noise,
            reduction="none")
        valid = action_mask.unsqueeze(-1).to(squared_error.dtype)
        return (squared_error * valid).sum() / (valid.sum() * self.action_dim).clamp_min(1)

    @torch.no_grad()
    def sample(self, observations: torch.Tensor, stochastic: bool = True) -> torch.Tensor:
        """Reverse the diffusion process; output one normalized action chunk."""
        if observations.ndim == 2:
            observations = observations.unsqueeze(0)
        batch = observations.shape[0]
        actions = torch.randn(batch, self.prediction_horizon, self.action_dim,
                              device=observations.device)
        for step in range(self.diffusion_steps - 1, -1, -1):
            timestep = torch.full((batch,), step, device=observations.device,
                                  dtype=torch.long)
            epsilon = self.predict_noise(actions, observations, timestep)
            alpha_bar = self.alpha_bars[step]
            predicted_clean = (actions - (1 - alpha_bar).sqrt() * epsilon) / alpha_bar.sqrt()
            predicted_clean = predicted_clean.clamp(-4, 4)
            if self.action_dim == 3:
                predicted_clean[..., 2] = predicted_clean[..., 2].clamp(-1, 1)
            if step:
                previous_bar = self.alpha_bars[step - 1]
                actions = (self.betas[step] * previous_bar.sqrt() / (1 - alpha_bar)
                           * predicted_clean
                           + self.alphas[step].sqrt() * (1 - previous_bar)
                           / (1 - alpha_bar) * actions)
                variance = self.betas[step] * (1 - previous_bar) / (1 - alpha_bar)
                if stochastic:
                    actions = actions + variance.sqrt() * torch.randn_like(actions)
            else:
                actions = predicted_clean
        return actions
