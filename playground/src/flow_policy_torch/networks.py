"""PyTorch port of networks.py — MLP modules for flow policy and value function."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from .math_utils import NormalDistribution


def _build_mlp(in_dim: int, hidden_dims: tuple[int, ...], out_dim: int) -> nn.Sequential:
    """Build an MLP with SiLU activations between hidden layers."""
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(nn.SiLU())
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class FlowMLP(nn.Module):
    """Policy network for flow matching.

    Takes (obs, x_t, t_embed) concatenated and predicts the velocity field.
    Equivalent to `flow_mlp_fwd` in the JAX code.

    Architecture: [obs_dim + action_dim + timestep_embed_dim] -> hidden -> action_dim
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        timestep_embed_dim: int,
        hidden_dims: tuple[int, ...] = (32, 32, 32, 32),
        output_scale: float = 0.25,
    ) -> None:
        super().__init__()
        in_dim = obs_dim + action_dim + timestep_embed_dim
        self.net = _build_mlp(in_dim, hidden_dims, action_dim)
        self.output_scale = output_scale

        # LeCun uniform init (matches the JAX lecun_uniform initializer)
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, mode="fan_in", nonlinearity="linear")
                nn.init.zeros_(m.bias)

    def forward(self, obs: Tensor, x_t: Tensor, t_embed: Tensor) -> Tensor:
        """
        Args:
            obs:    (*, obs_dim)
            x_t:    (*, action_dim)
            t_embed:(*, timestep_embed_dim)
        Returns:
            velocity: (*, action_dim)
        """
        x = torch.cat([obs, x_t, t_embed], dim=-1)
        return self.net(x) * self.output_scale


class ValueMLP(nn.Module):
    """Critic / value network.

    Takes obs and returns a scalar value estimate.
    Equivalent to `value_mlp_fwd` in the JAX code.

    Architecture: [obs_dim] -> hidden -> 1
    """

    def __init__(
        self,
        obs_dim: int,
        hidden_dims: tuple[int, ...] = (256, 256, 256, 256, 256),
    ) -> None:
        super().__init__()
        self.net = _build_mlp(obs_dim, hidden_dims, 1)

        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, mode="fan_in", nonlinearity="linear")
                nn.init.zeros_(m.bias)

    def forward(self, obs: Tensor) -> Tensor:
        """
        Args:
            obs: (*, obs_dim)
        Returns:
            value: (*,)
        """
        return self.net(obs).squeeze(-1)


class GaussianPolicyMLP(nn.Module):
    """Gaussian policy that outputs mean + std.

    Equivalent to `gaussian_policy_fwd` in the JAX code.
    Architecture: [obs_dim] -> hidden -> action_dim * 2  (split into mean, log_std)
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, ...] = (32, 32, 32, 32),
    ) -> None:
        super().__init__()
        self.net = _build_mlp(obs_dim, hidden_dims, action_dim * 2)

        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, mode="fan_in", nonlinearity="linear")
                nn.init.zeros_(m.bias)

    def forward(self, obs: Tensor) -> NormalDistribution:
        """
        Args:
            obs: (*, obs_dim)
        Returns:
            NormalDistribution with loc/scale shape (*, action_dim)
        """
        out = self.net(obs)
        mean, log_scale = out.chunk(2, dim=-1)
        scale = torch.nn.functional.softplus(log_scale) + 1e-3
        return NormalDistribution(loc=mean, scale=scale)